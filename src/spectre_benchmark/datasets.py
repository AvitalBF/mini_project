"""Dataset adapters: list (case_id, label, group) rows and materialize ONE scan at a time to a temp file.

Every adapter is strictly read-only on the NAS. `materialize(case, tmpdir)` writes at most one scan
into `tmpdir` (the caller deletes it in a try/finally) and returns a path that MONAI's
LoadImage(NibabelReader) reads exactly like MosMedData's .nii.gz files:

  PANORAMA   .nii.gz member streamed out of batch_*.zip (bytes copied verbatim, no re-encoding)
  RSNA_CSF   one study's DICOM slices extracted from the zip -> SimpleITK series reader -> .nii
  RSNA_PE    same, for the RSNA STR PE zip (one series per study)
  PI-CAI     T2W .mha (already extracted on the NAS) -> SimpleITK -> .nii   [MRI, see INTENSITY]

SimpleITK applies DICOM RescaleSlope/Intercept (-> HU) and writes the LPS geometry as a correct NIfTI
affine, so MONAI's Orientation(RAS)/Spacing see the same physical geometry as with a native NIfTI.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

NAS = Path("/mnt/nas/CT_project_datasets")
OUT_ROOT = Path("/workspace/outputs/spectre_benchmark")


@dataclass(frozen=True)
class Case:
    case_id: str
    label: int
    group: str   # patient id, for patient-level CV splits
    source: str  # file path or zip-member key


class Adapter:
    name: str
    modality: str = "CT"
    intensity: str = "hu"  # "hu" (SPECTRE default) or "mri_percentile"
    fmt: str
    task: str
    class_names: list[str]

    def cases(self) -> list[Case]:
        raise NotImplementedError

    def materialize(self, case: Case, tmpdir: Path) -> Path:
        raise NotImplementedError

    def close(self) -> None:
        pass


def _zip_index(zip_path: Path, cache_name: str, key_fn) -> dict[str, list[str]]:
    """Group zip members by key_fn(name) (None = skip). Listing a 500 GB zip takes ~30 s, so cache it
    under outputs/ (never next to the zip)."""
    cache = OUT_ROOT / "_index" / cache_name
    st = zip_path.stat()
    if cache.exists():
        d = json.loads(gzip.decompress(cache.read_bytes()))
        if d["size"] == st.st_size and d["mtime"] == st.st_mtime:
            return d["index"]
    index: dict[str, list[str]] = {}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            k = key_fn(name)
            if k is not None:
                index.setdefault(k, []).append(name)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps({"size": st.st_size, "mtime": st.st_mtime, "index": index}).encode()))
    tmp.replace(cache)
    return index


IMPLICIT_LE = b"1.2.840.10008.1.2"


def _strip_bad_meta(path: Path) -> bool:
    """Some RSNA-PE files have a 'DICM' preamble whose file-meta group holds only (0002,0010)
    (no group length / SOP UIDs); GDCM then rejects the file. If the transfer syntax is implicit VR
    little endian, drop preamble + group 0002 so GDCM reads the raw dataset (which it handles).
    Only ever applied to our temp copy."""
    import struct

    b = path.read_bytes()
    if b[128:132] != b"DICM":
        return False
    i, ts = 132, None
    while i + 8 <= len(b) and struct.unpack("<H", b[i:i + 2])[0] == 2:
        tag_e, vr = struct.unpack("<H", b[i + 2:i + 4])[0], b[i + 4:i + 6]
        if vr in (b"OB", b"OW", b"UN", b"SQ", b"UT"):
            n, v0 = struct.unpack("<I", b[i + 8:i + 12])[0], i + 12
        else:
            n, v0 = struct.unpack("<H", b[i + 6:i + 8])[0], i + 8
        if tag_e == 0x0010:
            ts = b[v0:v0 + n].rstrip(b"\0 ")
        i = v0 + n
    if ts != IMPLICIT_LE:
        return False
    path.write_bytes(b[i:])
    return True


def _dicom_dir_to_nifti(dcm_dir: Path, out: Path) -> Path:
    import SimpleITK as sitk

    ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(dcm_dir))
    if not ids and sum(_strip_bad_meta(p) for p in dcm_dir.iterdir()):
        ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(dcm_dir))
    if not ids:
        raise RuntimeError("no DICOM series found")
    # largest series if a study ever holds more than one (sorted by slice position by GDCM)
    files = max((sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(dcm_dir), s) for s in ids), key=len)
    if len(files) < 16:
        raise RuntimeError(f"only {len(files)} slices in series")
    r = sitk.ImageSeriesReader()
    r.SetFileNames(files)
    img = r.Execute()
    sitk.WriteImage(img, str(out), useCompression=False)
    return out


class _ZipDicom(Adapter):
    fmt = "DICOM in zip"
    zip_path: Path
    member_re: re.Pattern

    def __init__(self) -> None:
        self._index = _zip_index(self.zip_path, f"{self.name}.json.gz",
                                 lambda n: (m.group(1) if (m := self.member_re.match(n)) else None))
        self._zip: zipfile.ZipFile | None = None

    def materialize(self, case: Case, tmpdir: Path) -> Path:
        members = self._index.get(case.source)
        if not members:
            raise FileNotFoundError(f"study {case.source} not in {self.zip_path.name}")
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.zip_path)
        dcm = tmpdir / "dcm"
        dcm.mkdir()
        for i, m in enumerate(members):  # flat names: avoids zip-slip from member paths
            with self._zip.open(m) as src, open(dcm / f"{i:05d}.dcm", "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
        out = _dicom_dir_to_nifti(dcm, tmpdir / "scan.nii")
        shutil.rmtree(dcm)  # keep only one copy of the scan on disk
        return out

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()


class RSNACSF(_ZipDicom):
    name = "RSNA_CSF"
    task = "binary: any cervical fracture (patient_overall)"
    class_names = ["no_fracture", "fracture"]
    root = NAS / "RSNA_CSF"
    zip_path = root / "rsna-2022-cervical-spine-fracture-detection.zip"
    member_re = re.compile(r"^train_images/([^/]+)/[^/]+\.dcm$")

    def cases(self) -> list[Case]:
        with open(self.root / "train.csv") as f:
            return [Case(r["StudyInstanceUID"], int(r["patient_overall"]), r["StudyInstanceUID"], r["StudyInstanceUID"])
                    for r in csv.DictReader(f)]


class RSNAPE(_ZipDicom):
    """RSNA STR Pulmonary Embolism. Study label: PE = negative_exam_for_pe==0 and indeterminate==0;
    the 157 indeterminate studies (neither PE nor negative) are excluded."""
    name = "RSNA_PED"
    task = "binary: PE present (negative_exam_for_pe=0); indeterminate excluded"
    class_names = ["no_PE", "PE"]
    root = NAS / "RSNA_PED"
    zip_path = root / "rsna-str-pulmonary-embolism-detection.zip"
    member_re = re.compile(r"^train/([^/]+)/[^/]+/[^/]+\.dcm$")

    def cases(self) -> list[Case]:
        study: dict[str, tuple[str, str]] = {}
        with open(self.root / "train.csv") as f:  # 1.8M slice rows; exam labels repeat per slice
            for r in csv.DictReader(f):
                study[r["StudyInstanceUID"]] = (r["negative_exam_for_pe"], r["indeterminate"])
        return [Case(s, 1 - int(neg), s, s) for s, (neg, ind) in study.items() if ind == "0"]


class Panorama(Adapter):
    name = "PANORAMA"
    fmt = "NIfTI .nii.gz in zip"
    task = "binary: PDAC vs non-PDAC (clinical_information.xlsx)"
    class_names = ["non-PDAC", "PDAC"]
    root = NAS / "PANORAMA"

    def __init__(self) -> None:
        self._where: dict[str, tuple[Path, str]] = {}
        for zp in sorted(self.root.glob("batch_*.zip")):
            with zipfile.ZipFile(zp) as z:
                for n in z.namelist():
                    if m := re.match(r"^(?:.*/)?(\d+_\d+)_0000\.nii\.gz$", n):
                        self._where[m.group(1)] = (zp, n)
        self._zips: dict[Path, zipfile.ZipFile] = {}

    def cases(self) -> list[Case]:
        rows = _read_xlsx(self.root / "panorama_labels" / "clinical_information.xlsx")
        lab = {"non-PDAC": 0, "PDAC": 1}
        return [Case(r["PANORAMA_study_id"], lab[r["label"]], r["PANORAMA_patient_id"], r["PANORAMA_study_id"])
                for r in rows]

    def materialize(self, case: Case, tmpdir: Path) -> Path:
        if case.source not in self._where:
            raise FileNotFoundError(f"{case.source}_0000.nii.gz not in any batch_*.zip")
        zp, member = self._where[case.source]
        z = self._zips.setdefault(zp, zipfile.ZipFile(zp))
        out = tmpdir / "scan.nii.gz"
        with z.open(member) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        return out

    def close(self) -> None:
        for z in self._zips.values():
            z.close()


class PICAI(Adapter):
    """PI-CAI is bi-parametric prostate MRI, not CT. We embed the axial T2W series.
    HU windowing is meaningless for MRI, so intensity uses 0.5/99.5 percentile scaling to [0, 1]
    (pass --intensity hu to force the exact CT pipeline instead)."""
    name = "PI-CAI"
    modality = "MRI (T2W)"
    intensity = "mri_percentile"
    fmt = "MHA (pre-extracted on NAS)"
    task = "binary: csPCa (case_csPCa YES/NO)"
    class_names = ["no_csPCa", "csPCa"]
    root = NAS / "PI-CAI"

    def cases(self) -> list[Case]:
        with open(self.root / "picai_labels" / "clinical_information" / "marksheet.csv") as f:
            return [Case(f"{r['patient_id']}_{r['study_id']}", int(r["case_csPCa"] == "YES"), r["patient_id"],
                         str(self.root / "picai_images_extracted" / f"{r['patient_id']}_{r['study_id']}_t2w.mha"))
                    for r in csv.DictReader(f)]

    def materialize(self, case: Case, tmpdir: Path) -> Path:
        import SimpleITK as sitk

        img = sitk.ReadImage(case.source)
        out = tmpdir / "scan.nii"
        sitk.WriteImage(img, str(out), useCompression=False)
        return out


def _read_xlsx(path: Path) -> list[dict[str, str]]:
    """Minimal stdlib reader for the first sheet of an .xlsx (shared + inline strings)."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        shared = []
        if "xl/sharedStrings.xml" in names:
            shared = ["".join(t.text or "" for t in si.iter(f"{ns}t"))
                      for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{ns}si")]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    table = []
    for row in sheet.iter(f"{ns}row"):
        cells = {}
        for c in row.findall(f"{ns}c"):
            col = re.match(r"[A-Z]+", c.get("r")).group()
            v = c.find(f"{ns}v")
            if v is not None:
                cells[col] = shared[int(v.text)] if c.get("t") == "s" else v.text
            elif (inl := c.find(f"{ns}is")) is not None:
                cells[col] = "".join(t.text or "" for t in inl.iter(f"{ns}t"))
        table.append(cells)
    header = table[0]
    return [{header[k]: r.get(k, "") for k in header} for r in table[1:] if r]


ADAPTERS = {"PI-CAI": PICAI, "RSNA_CSF": RSNACSF, "PANORAMA": Panorama, "RSNA_PED": RSNAPE}
