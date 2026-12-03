#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EOD-AV - Revision y anonimizacion manual de videos por lotes (Windows / Ubuntu)
==============================================================================

Complementa la anonimizacion automatica de procesamientoMCAP.py (YuNet + YOLO):
permite revisar los MP4 ya anonimizados, marcar rostros/placas que el modelo no
detecto y aplicar el MISMO blur gaussiano del script automatico.

Principios:
  * El video corregido conserva nombre, codec (MPEG-4 Part 2 / mp4v), resolucion,
    fps, time_base, numero de frames y timestamps. Solo se recodifican los GOP
    (bloques de ~1 s entre keyframes) que contienen cajas nuevas; el resto del
    archivo se copia sin recodificar y queda identico bit a bit.
  * Si un video no requiere cambios, no se toca: se deja la nota en su JSON.
  * Todo queda auditable: <camara>.manual_anon.json por video y un manifiesto CSV
    por revisor en manifests/revision_manual/.

Subcomandos (sin subcomando se abre la interfaz grafica):
  gui          Lanzador grafico (Tkinter)
  revisar      Visor OpenCV para revisar un video y marcar cajas
  renderizar   Aplicar las cajas al MP4 (render quirurgico + verificacion)
  no-requiere  Marcar un video como "no requirio anonimizacion manual"
  estado       Tabla de estado del repositorio local
  descargar    Descargar de Hugging Face los MP4/JSON de un segmento
  subir        Subir a Hugging Face los resultados de un segmento
  liberar      Borrar los MP4 locales de un segmento ya cerrado

Requisitos: Python >= 3.8, opencv-python, numpy, ffmpeg/ffprobe en el PATH.
Opcional: huggingface_hub (descarga/subida). Ubuntu: sudo apt install python3-tk
"""
from __future__ import annotations

import argparse
import bisect
import csv
import datetime as dt
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, OrderedDict
from fractions import Fraction
from pathlib import Path

TOOL_VERSION = "1.1.0"
REPO_ID_DEFAULT = "EOD-AV/EOD-AV"
REVISION_DEFAULT = "development"
SIDECAR_FORMAT = "eodav-manual-anonymization-v2"
SIDECAR_SUFFIX = ".manual_anon.json"
BACKUP_DIRNAME = ".respaldo_manual"
MANIFEST_DIR = Path("manifests") / "revision_manual"
CONFIG_DIR = Path.home() / ".eodav_revision_manual"
CONFIG_PATH = CONFIG_DIR / "config.json"
NOTE_NO_REQUIERE = "Revisado manualmente: no se requirieron anonimizaciones adicionales."

# Mismos parametros por defecto que la ejecucion de procesamientoMCAP.py
DEFAULT_BLUR = {"method": "gaussian", "strength": 0.65, "margin": 0.20, "max_kernel": 151}
COVERAGE_MIN = 0.95  # fraccion de frames vistos para aceptar "no requiere" sin aviso

STATUS_LABELS = {
    "sin_revisar": "Pendiente",
    "en_progreso": "En progreso",
    "pendiente_render": "Cajas sin aplicar",
    "anonimizado": "Anonimizado",
    "no_requiere": "No requiere",
}
CLASSES = {"1": "face", "2": "license_plate"}
CLASS_COLORS = {"face": (255, 120, 0), "license_plate": (0, 215, 255)}

IS_WIN = os.name == "nt"


# --------------------------------------------------------------------------- #
# Utilidades generales
# --------------------------------------------------------------------------- #
class EodavError(RuntimeError):
    pass


def setup_stdio() -> None:
    """Evita errores de codificacion (acentos) en consolas Windows y pipes."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception:
            pass


def popen_kwargs() -> dict:
    # Evita que se abran consolas negras al lanzar ffmpeg desde la GUI en Windows.
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if IS_WIN else {}


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          **popen_kwargs())
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace")[-3000:]
        raise EodavError(f"Fallo: {' '.join(map(str, cmd[:6]))} ...\n{tail}")
    return proc


def require_ffmpeg() -> None:
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        raise EodavError(f"No se encuentra {', '.join(missing)} en el PATH. "
                        "Windows: instala ffmpeg (gyan.dev) y agrega bin/ al PATH. "
                        "Ubuntu: sudo apt install ffmpeg")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip()).strip("_").lower() or "revisor"


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def human_size(n: float | None) -> str:
    if not n:
        return "-"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.2f} {unit}"
        n /= 1024
    return "-"


def to_ranges(indices) -> list[list[int]]:
    """{1,2,3,7} -> [[1,3],[7,7]] (inclusivos)."""
    out: list[list[int]] = []
    for i in sorted(set(indices)):
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def from_ranges(ranges) -> set[int]:
    s: set[int] = set()
    for a, b in ranges or []:
        s.update(range(int(a), int(b) + 1))
    return s


def load_config() -> dict:
    cfg = {"repo": "", "revisor": "", "revision": REVISION_DEFAULT, "repo_id": REPO_ID_DEFAULT,
            "respaldo": True, "max_width": 1280}
    try:
        cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    except Exception:
        pass
    return cfg


def save_config(cfg: dict) -> None:
    try:
        atomic_write_text(CONFIG_PATH, json.dumps(cfg, indent=2, ensure_ascii=False))
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Rutas dentro del repositorio EOD-AV
#   sessions/<sesion>/segments/<NNN>/videos/<camara>.mp4
#   sessions/<sesion>/segments/<NNN>/annotations/<camara>.json   (deteccion YOLO)
#   sessions/<sesion>/segments/<NNN>/annotations/<camara>.manual_anon.json
# --------------------------------------------------------------------------- #
class VideoPaths:
    def __init__(self, video: Path):
        self.video = Path(video).resolve()
        self.camera = self.video.stem
        seg_dir = self.video.parent.parent
        self.ann_dir = seg_dir / "annotations"
        self.sidecar = self.ann_dir / f"{self.camera}{SIDECAR_SUFFIX}"
        self.detections = self.ann_dir / f"{self.camera}.json"
        self.backup = self.video.parent / BACKUP_DIRNAME / self.video.name
        self.segment = seg_dir.name
        self.session = seg_dir.parent.parent.name if seg_dir.parent.name == "segments" else ""
        self.repo_root = (seg_dir.parent.parent.parent.parent
                          if seg_dir.parent.name == "segments" else None)


def find_repo_root(path: Path) -> Path | None:
    for parent in [path, *path.parents]:
        if (parent / "sessions").is_dir():
            return parent
    return None


# --------------------------------------------------------------------------- #
# ffprobe: estructura del stream (keyframes, pts, tamanos)
# --------------------------------------------------------------------------- #
class VideoInfo:
    def __init__(self, path: Path):
        require_ffmpeg()
        self.path = Path(path)
        out = run_cmd(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
                        "-show_format", "-of", "json", str(path)]).stdout
        meta = json.loads(out)
        if not meta.get("streams"):
            raise EodavError(f"Sin stream de video: {path}")
        s = meta["streams"][0]
        self.codec = s.get("codec_name")
        self.profile = s.get("profile")
        self.pix_fmt = s.get("pix_fmt")
        self.width = int(s["width"])
        self.height = int(s["height"])
        self.r_frame_rate = s.get("r_frame_rate", "12/1")
        self.fps = Fraction(self.r_frame_rate)
        self.time_base = s.get("time_base", "1/12288")
        self.has_b_frames = int(s.get("has_b_frames", 0) or 0)
        self.size = int(meta.get("format", {}).get("size") or path.stat().st_size)

        out = run_cmd(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "packet=pts,size,flags", "-of", "json", str(path)]).stdout
        packets = json.loads(out).get("packets", [])
        if not packets:
            raise EodavError(f"Video sin paquetes: {path}")
        self.pts = [int(p["pts"]) for p in packets]
        self.sizes = [int(p["size"]) for p in packets]
        self.keyframes = [i for i, p in enumerate(packets) if "K" in p.get("flags", "")]
        self.n = len(packets)
        if not self.keyframes or self.keyframes[0] != 0:
            raise EodavError("El primer paquete no es keyframe; formato no soportado")
        gops = [b - a for a, b in zip(self.keyframes, self.keyframes[1:] + [self.n])]
        self.gop = Counter(gops).most_common(1)[0][0]

    def signature(self) -> dict:
        return {"codec": self.codec, "profile": self.profile, "pix_fmt": self.pix_fmt,
                "width": self.width, "height": self.height, "r_frame_rate": self.r_frame_rate,
                "time_base": self.time_base, "frames": self.n}

    def gop_of(self, idx: int) -> int:
        return bisect.bisect_right(self.keyframes, idx) - 1

    def gop_bounds(self, g: int) -> tuple[int, int]:
        start = self.keyframes[g]
        end = self.keyframes[g + 1] if g + 1 < len(self.keyframes) else self.n
        return start, end

    def runs_for(self, frames) -> list[tuple[int, int]]:
        """Agrupa los GOP que contienen frames editados en tramos contiguos [a, b)."""
        gops = sorted({self.gop_of(i) for i in frames if 0 <= i < self.n})
        runs: list[list[int]] = []
        for g in gops:
            a, b = self.gop_bounds(g)
            if runs and runs[-1][1] == a:
                runs[-1][1] = b
            else:
                runs.append([a, b])
        return [tuple(r) for r in runs]


# --------------------------------------------------------------------------- #
# Blur (identico en forma al de procesamientoMCAP.blur_only)
# --------------------------------------------------------------------------- #
def expand_box(box, width: int, height: int, margin: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    return (max(0, min(width, int(x1 - margin * bw))),
            max(0, min(height, int(y1 - margin * bh))),
            max(0, min(width, int(x2 + margin * bw))),
            max(0, min(height, int(y2 + margin * bh))))


def _kernel(side: int, strength: float, max_k: int) -> int:
    k = max(3, int(side * strength))
    k += (k % 2 == 0)
    max_k = max_k if max_k % 2 else max_k - 1
    return min(k, max_k)


def blur_region(img, box, strength: float, max_k: int) -> None:
    import cv2
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    k = _kernel(max(x2 - x1, y2 - y1), strength, max_k)
    roi[:] = cv2.GaussianBlur(roi, (k, k), 0)


def blur_bgr(frame, bbox, params: dict) -> None:
    """Para la vista previa del visor (BGR)."""
    h, w = frame.shape[:2]
    box = expand_box(bbox, w, h, params["margin"])
    blur_region(frame, box, params["strength"], params["max_kernel"])


def blur_yuv420(buf, width: int, height: int, bbox, params: dict) -> None:
    """Aplica el blur directamente sobre los planos Y, U, V (yuv420p).

    Al ser el filtro gaussiano lineal, equivale al blur en BGR del script
    automatico, pero evita la conversion YUV->BGR->YUV en todo el resto del
    frame (menos perdida en los GOP recodificados).
    """
    cw, ch = width // 2, height // 2
    y = buf[: width * height].reshape(height, width)
    u = buf[width * height: width * height + cw * ch].reshape(ch, cw)
    v = buf[width * height + cw * ch: width * height + 2 * cw * ch].reshape(ch, cw)
    x1, y1, x2, y2 = expand_box(bbox, width, height, params["margin"])
    blur_region(y, (x1, y1, x2, y2), params["strength"], params["max_kernel"])
    cbox = (x1 // 2, y1 // 2, min(cw, (x2 + 1) // 2), min(ch, (y2 + 1) // 2))
    blur_region(u, cbox, params["strength"], params["max_kernel"] // 2)
    blur_region(v, cbox, params["strength"], params["max_kernel"] // 2)


# --------------------------------------------------------------------------- #
# Sidecar JSON (<camara>.manual_anon.json)
# --------------------------------------------------------------------------- #
class Sidecar:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict = {
            "format": SIDECAR_FORMAT,
            "tool_version": TOOL_VERSION,
            "video_file": None,
            "session": None,
            "segment": None,
            "camera_topic": None,
            "width": None, "height": None, "fps": None, "total_frames": None,
            "bbox_format": "xyxy_absolute_pixels_x2_y2_exclusive",
            "blur": dict(DEFAULT_BLUR),
            "status": "sin_revisar",
            "note": None,
            "reviewer": None,
            "updated_at": None,
            "next_box_id": 1,
            "review": {"frames_seen": [], "coverage": 0.0, "history": []},
            "frames": [],
            "render": None,
        }
        self.boxes: dict[int, list[dict]] = {}
        self.stamps: dict[int, dict] = {}
        if self.path.is_file():
            self._load()

    def _load(self) -> None:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if raw.get("format") == "eodav-manual-anonymization-v1":
            # Compatibilidad con las pruebas hechas con manual_anonimizar.py
            for k in ("video_file", "width", "height", "fps", "total_frames"):
                self.data[k] = raw.get(k)
            self.data["status"] = "en_progreso"
            raw_frames = raw.get("frames", [])
        else:
            self.data.update({k: v for k, v in raw.items() if k != "frames"})
            raw_frames = raw.get("frames", [])
        next_id = int(self.data.get("next_box_id") or 1)
        for fr in raw_frames:
            idx = int(fr["frame_index"])
            items = []
            for b in fr.get("manual_boxes", []):
                if "id" not in b:
                    b["id"] = next_id
                    next_id += 1
                b.setdefault("source", "manual")
                b.setdefault("applied", False)
                items.append(b)
            if items:
                self.boxes[idx] = items
            if fr.get("log_time_ns") is not None:
                self.stamps[idx] = {"log_time_ns": fr.get("log_time_ns"),
                                    "publish_time_ns": fr.get("publish_time_ns")}
        self.data["next_box_id"] = next_id

    # -- acceso
    @property
    def status(self) -> str:
        return self.data.get("status") or "sin_revisar"

    @property
    def blur(self) -> dict:
        b = dict(DEFAULT_BLUR)
        b.update(self.data.get("blur") or {})
        return b

    def new_id(self) -> int:
        i = int(self.data.get("next_box_id") or 1)
        self.data["next_box_id"] = i + 1
        return i

    def count_boxes(self) -> int:
        return sum(len(v) for v in self.boxes.values())

    def pending_boxes(self) -> int:
        return sum(1 for v in self.boxes.values() for b in v if not b.get("applied"))

    def seen(self) -> set[int]:
        return from_ranges(self.data["review"].get("frames_seen"))

    def coverage(self) -> float:
        return float(self.data["review"].get("coverage") or 0.0)

    def set_seen(self, seen: set[int], total: int) -> None:
        self.data["review"]["frames_seen"] = to_ranges(seen)
        self.data["review"]["coverage"] = round(len(seen) / max(1, total), 4)

    def fill_video_meta(self, video: Path, width, height, fps, total) -> None:
        vp = VideoPaths(video)
        self.data.update({"video_file": video.name, "session": vp.session, "segment": vp.segment,
                          "width": int(width), "height": int(height), "fps": float(fps),
                          "total_frames": int(total)})

    def recompute_status(self, reviewer: str | None = None) -> None:
        if self.data.get("needs_rerender") or self.pending_boxes():
            # Cajas nuevas sin aplicar, o se borro una caja ya aplicada (re-render
            # desde el respaldo del original)
            self.data["status"] = "pendiente_render"
            self.data["note"] = None
        elif self.count_boxes():
            self.data["status"] = "anonimizado"
        elif self.status != "no_requiere":
            self.data["status"] = "en_progreso"
        if reviewer:
            self.data["reviewer"] = reviewer

    def save(self) -> None:
        frames = []
        for idx in sorted(self.boxes):
            items = self.boxes.get(idx) or []
            if not items:
                continue
            entry = {"frame_index": idx}
            entry.update(self.stamps.get(idx, {}))
            entry["manual_boxes"] = items
            frames.append(entry)
        payload = dict(self.data)
        payload["format"] = SIDECAR_FORMAT
        payload["tool_version"] = TOOL_VERSION
        payload["updated_at"] = utc_now()
        payload["frames"] = frames
        atomic_write_text(self.path, json.dumps(payload, indent=2, ensure_ascii=False))


def load_detections(path: Path) -> tuple[dict[int, dict], list[int], str | None]:
    """Lee el JSON urban-object-detections-v1 del script automatico.

    Devuelve timestamps por frame, frames con personas y el topic de la camara.
    """
    if not path or not path.is_file():
        return {}, [], None
    data = json.loads(path.read_text(encoding="utf-8"))
    stamps, persons = {}, []
    for fr in data.get("frames", []):
        idx = int(fr["frame_index"])
        stamps[idx] = {"log_time_ns": fr.get("log_time_ns"),
                       "publish_time_ns": fr.get("publish_time_ns")}
        if any(d.get("group") == "person" for d in fr.get("detections", [])):
            persons.append(idx)
    return stamps, persons, data.get("camera_topic")


# --------------------------------------------------------------------------- #
# Manifiesto CSV por revisor (sin conflictos si trabajan varias personas)
# --------------------------------------------------------------------------- #
MANIFEST_FIELDS = ["fecha_utc", "revisor", "sesion", "segmento", "camara", "video", "estado",
                   "cajas", "frames_con_cajas", "gops_recodificados", "frames_recodificados",
                   "bytes_antes", "bytes_despues", "sha256_antes", "sha256_despues",
                   "verificacion", "cobertura_revision", "nota"]


def append_manifest(repo_root: Path | None, reviewer: str, row: dict) -> Path | None:
    if repo_root is None:
        return None
    path = repo_root / MANIFEST_DIR / f"revisor_{slug(reviewer or 'sin_nombre')}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in MANIFEST_FIELDS})
    return path


# --------------------------------------------------------------------------- #
# Render quirurgico por GOP
# --------------------------------------------------------------------------- #
def _read_exact(stream, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        b = stream.read(n - got)
        if not b:
            break
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


def packet_md5s(path: Path) -> list[str]:
    out = run_cmd(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy",
                    "-f", "framemd5", "-"]).stdout.decode("utf-8", "replace")
    return [ln.rsplit(",", 1)[1].strip() for ln in out.splitlines()
            if ln and not ln.startswith("#")]


def decoded_md5s(path: Path) -> list[str]:
    proc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
                            "-f", "framemd5", "-"], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, **popen_kwargs())
    err = proc.stderr.decode("utf-8", "replace").strip()
    if proc.returncode != 0 or err:
        raise EodavError(f"Errores al decodificar {path.name}: {err[-1500:]}")
    return [ln.rsplit(",", 1)[1].strip() for ln in proc.stdout.decode().splitlines()
            if ln and not ln.startswith("#")]


class _Bits:
    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def u(self, n: int) -> int:
        v = 0
        for _ in range(n):
            byte = self.data[self.pos >> 3] if (self.pos >> 3) < len(self.data) else 0
            v = (v << 1) | ((byte >> (7 - (self.pos & 7))) & 1)
            self.pos += 1
        return v


def mpeg4_timing(path: Path) -> tuple[int, list[tuple[str, int]]]:
    """Reloj interno del bitstream MPEG-4 Part 2 de cada frame.

    Cada GOP lleva un encabezado GOV con su hora (hh:mm:ss) y cada VOP un
    incremento relativo. Algunos reproductores (p. ej. el de Windows) usan este
    reloj en lugar del del contenedor: si no continua, el video se congela/salta.
    Devuelve (time_increment_resolution, [(tipo, tiempo_absoluto_en_ticks), ...]).
    Lee el flujo por bloques para no cargar videos de 1 GB en memoria.
    """
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
                            "-c", "copy", "-bsf:v", "dump_extra=freq=keyframe", "-f", "m4v",
                            "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            **popen_kwargs())
    res = bits = None
    base, out = 0, []
    buf = b""
    eof = False
    while not eof:
        chunk = proc.stdout.read(4 * 1024 * 1024)
        eof = not chunk
        buf += chunk
        pos, keep = 0, None
        while True:
            j = buf.find(b"\x00\x00\x01", pos)
            if j < 0:
                break
            if j + 48 > len(buf) and not eof:
                keep = j  # encabezado incompleto: se procesa con el siguiente bloque
                break
            if j + 4 > len(buf):
                break
            code, pos = buf[j + 3], j + 4
            if code == 0x20 and res is None:
                b = _Bits(buf[j + 4:j + 48])
                b.u(1), b.u(8)
                if b.u(1):
                    b.u(7)
                if b.u(4) == 15:
                    b.u(16)
                if b.u(1):
                    b.u(3)
                    if b.u(1):
                        b.u(79)
                b.u(2), b.u(1)
                res = b.u(16)
                bits = max(1, (res - 1).bit_length())
            elif code == 0xB3:
                g = _Bits(buf[j + 4:j + 8])
                h, m = g.u(5), g.u(6)
                g.u(1)
                base = h * 3600 + m * 60 + g.u(6)
            elif code == 0xB6 and res is not None:
                g = _Bits(buf[j + 4:j + 16])
                t = g.u(2)
                mod = 0
                while g.u(1):
                    mod += 1
                g.u(1)
                inc = g.u(bits)
                secs = base + mod
                if t != 2:
                    base = secs
                out.append(("IPBS"[t], secs * res + inc))
        if keep is None:
            keep = max(pos, len(buf) - 3)
        buf = buf[keep:]
    proc.stdout.close()
    if proc.wait() != 0 or res is None:
        raise EodavError(f"No se pudo leer el reloj MPEG-4 de {path.name}: "
                        f"{proc.stderr.read().decode('utf-8', 'replace')[-500:]}")
    return res, out


def vol_header(path: Path) -> bytes:
    """Encabezado VOL (configuracion del decodificador) sin el bloque user_data."""
    raw = run_cmd(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy",
                    "-bsf:v", "dump_extra=freq=keyframe", "-frames:v", "1", "-f", "m4v",
                    "-"]).stdout
    i = raw.find(b"\x00\x00\x01\x20")
    if i < 0:
        raise EodavError(f"No se encontro el encabezado VOL en {path.name}")
    j = raw.find(b"\x00\x00\x01", i + 4)
    return raw[i:j if j > 0 else len(raw)]


def version_tuple(v) -> tuple:
    try:
        return tuple(int(x) for x in str(v).split("."))
    except ValueError:
        return (0,)


def legacy_render_frames(sc: "Sidecar") -> list[int]:
    """Frames recodificados por versiones < 1.0.2 (VOL incompatible: cortes en Windows)."""
    r = sc.data.get("render") or {}
    if not r or version_tuple(r.get("tool_version", "0")) >= (1, 0, 2):
        return []
    return [i for a, b in r.get("reencoded_ranges", []) for i in range(int(a), int(b) + 1)]


def clock_bad_frames(path: Path, info: VideoInfo) -> list[int]:
    """Frames cuyo reloj interno MPEG-4 no coincide con su timestamp del contenedor."""
    res, times = mpeg4_timing(path)
    if len(times) != info.n:
        raise EodavError(f"Reloj MPEG-4: {len(times)} VOP para {info.n} frames")
    num, den = (int(x) for x in info.time_base.split("/"))
    return [i for i, (_, ticks) in enumerate(times)
            if abs(ticks - info.pts[i] * num * res / den) > 0.5]


def encode_run(raw_path: Path, info: VideoInfo, q: int, out: Path, start_frame: int) -> int:
    # setpts desplaza el reloj para que los encabezados GOV/VOP continuen el tiempo
    # del video original (en vez de reiniciar en 00:00:00 en cada tramo).
    # -threads 1: con varios hilos ffmpeg activa marcadores de resincronizacion
    # (resync_marker_disable=0), incompatibles con el encabezado VOL del original;
    # el decodificador de Windows trata esos frames como corruptos y congela la imagen.
    run_cmd(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                "-s", f"{info.width}x{info.height}", "-framerate", info.r_frame_rate,
                "-i", str(raw_path), "-vf", f"setpts=PTS+{start_frame}/(FRAME_RATE*TB)",
                "-fps_mode", "passthrough", "-threads", "1", "-c:v", "mpeg4", "-q:v", str(q),
                "-g", str(info.gop), "-bf", "0", "-pix_fmt", "yuv420p", "-tag:v", "mp4v",
                "-video_track_timescale", info.time_base.split("/")[-1],
                "-an", "-map_metadata", "-1", str(out)])
    return out.stat().st_size


def render_video(video: Path, keep_backup: bool = True, reviewer: str | None = None,
                full_decode_check: bool = True, log=print) -> dict:
    require_ffmpeg()
    import numpy as np

    vp = VideoPaths(video)
    if not vp.video.is_file():
        raise EodavError(f"No existe el video: {vp.video}")
    sc = Sidecar(vp.sidecar)
    if not vp.sidecar.is_file():
        raise EodavError(f"No hay anotaciones manuales: {vp.sidecar}")
    params = sc.blur

    from_backup = vp.backup.is_file()
    source = vp.backup if from_backup else vp.video
    to_apply: dict[int, list[dict]] = {}
    for idx, items in sc.boxes.items():
        sel = items if from_backup else [b for b in items if not b.get("applied")]
        if sel:
            to_apply[idx] = sel
    if not to_apply:
        if sc.data.get("needs_rerender") and from_backup:
            log("Sin cajas: se restaura el video original desde el respaldo.")
            os.replace(vp.backup, vp.video)
            sc.data.pop("needs_rerender", None)
            sc.data["render"] = None
            sc.data["status"] = "en_progreso"
            sc.save()
            return {"restaurado": True}

    log(f"Fuente: {source.name}{' (respaldo original)' if from_backup else ''}")
    info = VideoInfo(source)
    if info.codec != "mpeg4" or info.has_b_frames:
        raise EodavError(f"Render quirurgico preparado para MPEG-4 Part 2 sin B-frames "
                        f"(recibido {info.codec}, b_frames={info.has_b_frames}).")
    if info.width % 2 or info.height % 2 or info.pix_fmt != "yuv420p":
        raise EodavError("Se requiere yuv420p con resolucion par.")
    if sc.data.get("total_frames") and int(sc.data["total_frames"]) != info.n:
        raise EodavError(f"El JSON indica {sc.data['total_frames']} frames y el video {info.n}.")

    bad_clock = clock_bad_frames(source, info)
    if bad_clock:
        log(f"Reloj interno MPEG-4 incorrecto en {len(bad_clock)} frames (render de una "
            f"version anterior): se corregira recodificando esos bloques.")
    legacy = [] if from_backup else legacy_render_frames(sc)
    if legacy:
        log(f"{len(legacy)} frames recodificados con una version anterior (encabezado "
            f"incompatible con el reproductor de Windows): se recodificaran de nuevo.")
    repair = set(bad_clock) | set(legacy)
    if not to_apply and not repair:
        raise EodavError("No hay cajas pendientes de aplicar.")
    runs = info.runs_for(set(to_apply) | repair)
    cuts = sorted({b for r in runs for b in r} - {0, info.n})
    bounds = [0] + cuts + [info.n]
    pieces = list(zip(bounds[:-1], bounds[1:]))
    run_set = set(runs)
    total_re = sum(b - a for a, b in runs)
    log(f"{info.n} frames | GOP={info.gop} | frames con cajas={len(to_apply)} | "
        f"tramos a recodificar={len(runs)} ({total_re} frames, "
        f"{100 * total_re / info.n:.1f}% del video)")

    tmp_out = vp.video.with_name(f".{vp.video.stem}.render_tmp.mp4")
    work = Path(tempfile.mkdtemp(prefix=".render_", dir=str(vp.video.parent)))
    report: dict = {}
    try:
        # 1) Cortar en piezas por keyframes SIN recodificar
        if cuts:
            run_cmd(["ffmpeg", "-v", "error", "-i", str(source), "-map", "0:v:0", "-c", "copy",
                     "-f", "segment", "-segment_frames", ",".join(map(str, cuts)),
                     "-reset_timestamps", "1", "p%05d.mp4"], cwd=work)
            piece_files = sorted(work.glob("p*.mp4"))
        else:
            single = work / "p00000.mp4"
            shutil.copyfile(source, single)
            piece_files = [single]
        if len(piece_files) != len(pieces):
            raise EodavError(f"Corte inesperado: {len(piece_files)} piezas, "
                             f"se esperaban {len(pieces)}")
        for (a, b), pf in zip(pieces, piece_files):
            n_pf = len(json.loads(run_cmd(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                           "-show_entries", "packet=pts", "-of", "json",
                                           str(pf)]).stdout).get("packets", []))
            if n_pf != b - a:
                raise EodavError(f"Pieza {pf.name}: {n_pf} frames, se esperaban {b - a}")

        # 2) Recodificar solo los tramos con cajas
        frame_bytes = info.width * info.height * 3 // 2
        reencoded: dict[int, Path] = {}
        for pi, ((a, b), pf) in enumerate(zip(pieces, piece_files)):
            if (a, b) not in run_set:
                continue
            raw = work / f"run{pi:05d}.yuv"
            dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(pf), "-f", "rawvideo",
                                    "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, **popen_kwargs())
            count = 0
            with raw.open("wb") as fo:
                while True:
                    data = _read_exact(dec.stdout, frame_bytes)
                    if len(data) < frame_bytes:
                        break
                    idx = a + count
                    if idx in to_apply:
                        buf = np.frombuffer(data, np.uint8).copy()
                        for item in to_apply[idx]:
                            blur_yuv420(buf, info.width, info.height, item["bbox"], params)
                        data = buf.tobytes()
                    fo.write(data)
                    count += 1
            if dec.wait() != 0:
                raise EodavError(f"Fallo al decodificar el tramo {a}-{b}")
            if count != b - a:
                raise EodavError(f"Tramo {a}-{b}: se decodificaron {count} frames")
            target = sum(info.sizes[a:b])
            tried: dict[int, int] = {}
            q = 3
            for _ in range(5):
                out = work / f"run{pi:05d}_q{q}.mp4"
                tried[q] = encode_run(raw, info, q, out, a)
                ratio = tried[q] / max(1, target)
                if ratio > 1.10 and q < 10 and (q + 1) not in tried:
                    q += 1
                elif ratio < 0.85 and q > 2 and (q - 1) not in tried:
                    q -= 1
                else:
                    break
            best_q = min(tried, key=lambda k: abs(tried[k] / target - 1.0))
            reencoded[pi] = work / f"run{pi:05d}_q{best_q}.mp4"
            raw.unlink(missing_ok=True)
            log(f"  tramo frames {a}-{b - 1}: {human_size(target)} -> "
                f"{human_size(tried[best_q])} (q={best_q})")

        # 2b) El reloj interno MPEG-4 (GOV/VOP) del tramo nuevo debe continuar el del
        #     video: cada frame i debe marcar exactamente su timestamp del contenedor.
        src_vol = vol_header(source)
        num, den = (int(x) for x in info.time_base.split("/"))
        src_res = mpeg4_timing(piece_files[0])[0]
        for pi, path in reencoded.items():
            a, b = pieces[pi]
            if vol_header(path) != src_vol:
                raise EodavError(f"Tramo {a}-{b - 1}: el encabezado VOL del tramo recodificado "
                                 f"difiere del original ({vol_header(path).hex()} vs "
                                 f"{src_vol.hex()}); se cancela para no producir cortes.")
            new_res, new_t = mpeg4_timing(path)
            expected = [round(info.pts[i] * num * new_res / den) for i in range(a, b)]
            if new_res != src_res or [t for _, t in new_t] != expected:
                raise EodavError(f"Tramo {a}-{b - 1}: el reloj interno MPEG-4 no continua el "
                                 f"del video (res {src_res}/{new_res}, esperado "
                                 f"{expected[:2]}, obtenido {[t for _, t in new_t[:2]]})")

        # 3) Concatenar sin recodificar
        final_list = [reencoded.get(i, pf) for i, pf in enumerate(piece_files)]
        (work / "lista.txt").write_text(
            "".join(f"file '{p.name}'\n" for p in final_list), encoding="utf-8")
        if tmp_out.exists():
            tmp_out.unlink()
        run_cmd(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", "lista.txt",
                 "-map", "0:v:0", "-c", "copy", "-video_track_timescale",
                 info.time_base.split("/")[-1], str(tmp_out)], cwd=work)

        # 4) Verificacion
        log("Verificando...")
        out_info = VideoInfo(tmp_out)
        if out_info.signature() != info.signature():
            raise EodavError(f"Caracteristicas distintas:\n{info.signature()}\n"
                             f"{out_info.signature()}")
        if out_info.pts != info.pts:
            raise EodavError("Los timestamps (pts) de salida no coinciden con el original")
        src_pk, out_pk = packet_md5s(source), packet_md5s(tmp_out)
        in_run = [False] * info.n
        for a, b in runs:
            for i in range(a, b):
                in_run[i] = True
        bad = [i for i in range(info.n) if not in_run[i] and src_pk[i] != out_pk[i]]
        if bad:
            raise EodavError(f"Frames fuera de los tramos editados cambiaron: {bad[:10]}")
        for pi, path in reencoded.items():
            a, b = pieces[pi]
            if packet_md5s(path) != out_pk[a:b]:
                raise EodavError(f"Tramo {a}-{b}: los paquetes no coinciden tras concatenar")
        if full_decode_check:
            log("  decodificando el video completo (control de errores)...")
            out_dec = decoded_md5s(tmp_out)
            if len(out_dec) != info.n:
                raise EodavError(f"Se decodificaron {len(out_dec)} de {info.n} frames")
            for pi, path in reencoded.items():
                a, b = pieces[pi]
                if decoded_md5s(path) != out_dec[a:b]:
                    raise EodavError(f"Tramo {a}-{b}: la decodificacion difiere del render")
        log("  OK: mismo codec/resolucion/fps/time_base/pts/frames; "
            f"{info.n - total_re} frames identicos bit a bit.")

        # 5) Reemplazo seguro con el mismo nombre
        sha_before = sha256_file(source)
        # El respaldo solo puede ser el MP4 publicado original: si el video ya fue
        # renderizado antes (sin respaldo), no se guarda una copia ya modificada.
        if keep_backup and not from_backup and not sc.data.get("render"):
            vp.backup.parent.mkdir(parents=True, exist_ok=True)
            os.replace(vp.video, vp.backup)
        os.replace(tmp_out, vp.video)
        sha_after = sha256_file(vp.video)
        size_after = vp.video.stat().st_size

        applied_ids = {b["id"] for items in to_apply.values() for b in items}
        for items in sc.boxes.values():
            for item in items:
                if from_backup or item["id"] in applied_ids:
                    item["applied"] = True
        sc.data.pop("needs_rerender", None)
        report = {
            "date_utc": utc_now(),
            "tool_version": TOOL_VERSION,
            "source": "respaldo_original" if from_backup else "video_publicado",
            "backup_kept": vp.backup.is_file(),
            "frames_with_boxes": len(to_apply),
            "clock_repaired_frames": len(bad_clock),
            "legacy_repaired_frames": len(legacy),
            "reencoded_ranges": [[a, b - 1] for a, b in runs],
            "reencoded_frames": total_re,
            "gop_size": info.gop,
            "bytes_before": info.size,
            "bytes_after": size_after,
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "verification": "OK",
            "signature": info.signature(),
        }
        sc.data["render"] = report
        sc.data["note"] = None
        sc.recompute_status(reviewer)
        sc.save()
        append_manifest(vp.repo_root, reviewer or sc.data.get("reviewer") or "", {
            "fecha_utc": report["date_utc"], "revisor": reviewer or sc.data.get("reviewer"),
            "sesion": vp.session, "segmento": vp.segment, "camara": vp.camera,
            "video": vp.video.name, "estado": sc.status, "cajas": sc.count_boxes(),
            "frames_con_cajas": len(sc.boxes), "gops_recodificados": len(runs),
            "frames_recodificados": total_re, "bytes_antes": info.size,
            "bytes_despues": size_after, "sha256_antes": sha_before,
            "sha256_despues": sha_after, "verificacion": "OK",
            "cobertura_revision": sc.coverage(),
            "nota": "render quirurgico por GOP"
                    + (f"; reparados {len(repair)} frames de renders anteriores" if repair else "")})
        delta = 100 * (size_after - info.size) / info.size
        log(f"[OK] {vp.video.name}: {human_size(info.size)} -> {human_size(size_after)} "
            f"({delta:+.2f}%)")
        return report
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if tmp_out.exists():
            tmp_out.unlink()


def mark_no_requiere(video: Path, reviewer: str, force: bool = False, log=print) -> None:
    vp = VideoPaths(video)
    sc = Sidecar(vp.sidecar)
    if sc.count_boxes():
        raise EodavError("El video tiene cajas manuales; no puede marcarse como 'no requiere'.")
    if sc.coverage() < COVERAGE_MIN and not force:
        raise EodavError(f"Solo se ha visto el {100 * sc.coverage():.0f}% del video. "
                         "Usa --forzar si igualmente quieres marcarlo.")
    if vp.video.is_file() and not sc.data.get("width"):
        info = VideoInfo(vp.video)
        sc.fill_video_meta(vp.video, info.width, info.height, float(info.fps), info.n)
    sc.data["status"] = "no_requiere"
    sc.data["note"] = NOTE_NO_REQUIERE
    sc.data["reviewer"] = reviewer
    sc.data["review"]["history"].append({"date_utc": utc_now(), "reviewer": reviewer,
                                         "action": "no_requiere"})
    sc.save()
    sha = sha256_file(vp.video) if vp.video.is_file() else ""
    append_manifest(vp.repo_root, reviewer, {
        "fecha_utc": utc_now(), "revisor": reviewer, "sesion": vp.session,
        "segmento": vp.segment, "camara": vp.camera, "video": vp.video.name,
        "estado": "no_requiere", "cajas": 0, "frames_con_cajas": 0,
        "bytes_antes": vp.video.stat().st_size if vp.video.is_file() else "",
        "sha256_antes": sha, "sha256_despues": sha, "verificacion": "sin_cambios",
        "cobertura_revision": sc.coverage(), "nota": NOTE_NO_REQUIERE})
    log(f"[OK] {vp.video.name}: marcado 'No requiere'. El video no se modifico.")


# --------------------------------------------------------------------------- #
# Lector de frames con acceso aleatorio preciso (para el visor)
# --------------------------------------------------------------------------- #
class FrameReader:
    """Busca siempre en keyframes y decodifica hacia adelante; verifica la posicion
    real con el timestamp del frame leido para no mostrar un frame equivocado."""

    def __init__(self, path: Path, info: VideoInfo, cache_size: int = 36):
        import cv2
        self.cv2 = cv2
        self.path = path
        self.info = info
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise EodavError(f"No se pudo abrir {path}")
        self.fps = float(info.fps)
        self.next_idx = 0
        self.cache: OrderedDict[int, object] = OrderedDict()
        self.cache_size = cache_size

    def _read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        idx = int(round(self.cap.get(self.cv2.CAP_PROP_POS_MSEC) * self.fps / 1000.0))
        return idx, frame

    def _remember(self, idx, frame) -> None:
        self.cache[idx] = frame
        self.cache.move_to_end(idx)
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)

    def get(self, i: int):
        i = max(0, min(self.info.n - 1, i))
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        g = self.info.gop_of(i)
        start = self.info.keyframes[g]
        if not (start <= self.next_idx <= i):
            for attempt in range(4):
                k = self.info.keyframes[max(0, g - attempt)]
                self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, k)
                got = self._read()
                if got is None:
                    continue
                idx, frame = got
                if idx <= i and idx == k:
                    self._remember(idx, frame)
                    self.next_idx = idx + 1
                    break
            else:
                # Ultimo recurso: lectura secuencial desde el inicio (lento pero exacto)
                self.cap.release()
                self.cap = self.cv2.VideoCapture(str(self.path))
                self.next_idx = 0
            if i in self.cache:
                return self.cache[i]
        while self.next_idx <= i:
            got = self._read()
            if got is None:
                break
            idx, frame = got
            self.next_idx = idx + 1
            self._remember(idx, frame)
        return self.cache.get(i)

    def close(self) -> None:
        self.cap.release()


# --------------------------------------------------------------------------- #
# Visor de revision (OpenCV)
# --------------------------------------------------------------------------- #
HELP_LINES = [
    "NAVEGACION  d/a o flechas: +-1 frame | c/z: +-1 s | C/Z: +-10 s | barra: ir a frame",
    "            ESPACIO: reproducir/pausa | [ ]: velocidad | n/b: sig./ant. tramo con personas",
    "CAJAS       arrastrar: nueva caja | clic derecho: borrar caja | u: deshacer",
    "            1: rostro | 2: placa | v: copiar cajas del frame anterior",
    "            k: fijar caja inicial | i: interpolar hasta la ultima caja del frame actual",
    "VISTA       p: vista previa del blur | +/-: zoom en el cursor | 0: sin zoom | h: ayuda",
    "GUARDAR     s: guardar | q: guardar y salir | m: 'No requiere' y salir | ESC: salir",
]

KEY_ALIASES = {
    # Flechas: Windows (waitKeyEx), GTK y Qt
    2555904: "right", 65363: "right", 0x1000014: "right",
    2424832: "left", 65361: "left", 0x1000012: "left",
}


class ReviewWindow:
    SPEEDS = [0.5, 1.0, 2.0, 4.0, 8.0]

    def __init__(self, video: Path, reviewer: str, max_width: int = 1280):
        import cv2
        import numpy as np
        self.cv2, self.np = cv2, np
        self.vp = VideoPaths(video)
        self.reviewer = reviewer or "sin_nombre"
        print("Analizando estructura del video (keyframes)...", flush=True)
        self.info = VideoInfo(self.vp.video)
        self.reader = FrameReader(self.vp.video, self.info)
        self.W, self.H, self.n = self.info.width, self.info.height, self.info.n
        self.fps = float(self.info.fps)

        self.sc = Sidecar(self.vp.sidecar)
        self.sc.fill_video_meta(self.vp.video, self.W, self.H, self.fps, self.n)
        stamps, persons, topic = load_detections(self.vp.detections)
        if topic:
            self.sc.data["camera_topic"] = topic
        self.sc.stamps.update(stamps)
        pset = set(persons)
        self.person_starts = [f for f in persons if f - 1 not in pset]
        self.params = self.sc.blur
        self.seen = self.sc.seen()
        other = self.sc.data.get("reviewer")
        if other and other != self.reviewer and self.sc.status == "en_progreso":
            print(f"[AVISO] Este video esta en progreso por '{other}'.", flush=True)
        self.session_start = utc_now()

        self.scale = min(1.0, max_width / float(self.W))
        self.dw, self.dh = int(round(self.W * self.scale)), int(round(self.H * self.scale))
        self.zoom = 1.0
        self.view = (0.0, 0.0, float(self.W), float(self.H))
        self.mouse = (self.dw // 2, self.dh // 2)

        self.idx = 0
        self.frame = None
        self.cls = "face"
        self.preview = False
        self.playing = False
        self.speed_i = 1
        self.drawing = False
        self.p0 = self.p1 = (0, 0)
        self.anchor: tuple[int, int] | None = None  # (frame, box_id)
        self.show_help = True
        self.message = ""
        self.message_until = 0.0
        self.confirm_no_req = False
        self.pending_seek: int | None = None
        self.tb_lock = False
        self.result = "salir"
        self.win = f"EOD-AV revision manual - {self.vp.session}/{self.vp.segment}/{self.vp.camera}"

    # --- utilidades de vista
    def say(self, text: str, secs: float = 3.0) -> None:
        self.message, self.message_until = text, time.time() + secs
        print(text, flush=True)

    def to_native(self, x: int, y: int) -> tuple[float, float]:
        vx, vy, vw, vh = self.view
        return vx + x * vw / self.dw, vy + y * vh / self.dh

    def to_disp(self, x: float, y: float) -> tuple[int, int]:
        vx, vy, vw, vh = self.view
        return int(round((x - vx) * self.dw / vw)), int(round((y - vy) * self.dh / vh))

    def set_zoom(self, z: float) -> None:
        z = max(1.0, min(8.0, z))
        cx, cy = self.to_native(*self.mouse)
        vw, vh = self.W / z, self.H / z
        vx = max(0.0, min(self.W - vw, cx - vw / 2))
        vy = max(0.0, min(self.H - vh, cy - vh / 2))
        self.zoom, self.view = z, (vx, vy, vw, vh)

    # --- cajas
    def boxes(self) -> list[dict]:
        return self.sc.boxes.get(self.idx, [])

    def add_box(self, idx: int, box: dict) -> None:
        self.sc.boxes.setdefault(idx, []).append(box)

    def box_at(self, x: float, y: float) -> dict | None:
        hits = [b for b in self.boxes()
                if b["bbox"][0] <= x < b["bbox"][2] and b["bbox"][1] <= y < b["bbox"][3]]
        if not hits:
            return None
        return min(hits, key=lambda b: (b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1]))

    def remove_box(self, box: dict) -> None:
        items = self.boxes()
        if box in items:
            items.remove(box)
            if box.get("applied"):
                self.sc.data["needs_rerender"] = True
                self.say("Caja ya aplicada eliminada: se re-renderizara desde el respaldo.")
            if not items:
                self.sc.boxes.pop(self.idx, None)

    def on_mouse(self, event, x, y, flags, param) -> None:
        cv2 = self.cv2
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing, self.p0, self.p1 = True, (x, y), (x, y)
            self.playing = False
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.p1 = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            (ax, ay), (bx, by) = self.to_native(*self.p0), self.to_native(x, y)
            x1, x2 = sorted((ax, bx))
            y1, y2 = sorted((ay, by))
            box = [max(0, int(x1)), max(0, int(y1)),
                   min(self.W, int(round(x2))), min(self.H, int(round(y2)))]
            if box[2] - box[0] >= 4 and box[3] - box[1] >= 4:
                bid = self.sc.new_id()
                self.add_box(self.idx, {"id": bid, "label": self.cls, "bbox": box,
                                        "source": "manual", "track": bid, "applied": False})
        elif event == cv2.EVENT_RBUTTONDOWN:
            b = self.box_at(*self.to_native(x, y))
            if b:
                self.remove_box(b)

    def on_trackbar(self, pos: int) -> None:
        if not self.tb_lock:
            self.pending_seek = int(pos)

    def copy_previous(self) -> None:
        prev = self.sc.boxes.get(self.idx - 1, [])
        if not prev:
            self.say("El frame anterior no tiene cajas.")
            return
        have = {b.get("track") for b in self.boxes()}
        added = 0
        for b in prev:
            if b.get("track") in have:
                continue
            self.add_box(self.idx, {"id": self.sc.new_id(), "label": b["label"],
                                    "bbox": list(b["bbox"]), "source": "copia",
                                    "track": b.get("track", b["id"]), "applied": False})
            added += 1
        self.say(f"Copiadas {added} cajas del frame anterior.")

    def interpolate(self) -> None:
        if self.anchor is None:
            self.say("Primero fija la caja inicial con 'k'.")
            return
        a_idx, a_id = self.anchor
        start = next((b for b in self.sc.boxes.get(a_idx, []) if b["id"] == a_id), None)
        end = self.boxes()[-1] if self.boxes() else None
        if start is None or end is None or a_idx == self.idx:
            self.say("Dibuja la caja final en otro frame antes de pulsar 'i'.")
            return
        if start["label"] != end["label"]:
            self.say("La clase de la caja inicial y final no coincide.")
            return
        track = start.get("track", start["id"])
        end["track"] = track
        lo, hi = sorted((a_idx, self.idx))
        b0, b1 = (start["bbox"], end["bbox"]) if a_idx < self.idx else (end["bbox"], start["bbox"])
        span = hi - lo
        for f in range(lo + 1, hi):
            items = self.sc.boxes.get(f, [])
            for old in [b for b in items if b.get("track") == track and b["source"] == "interp"]:
                if old.get("applied"):
                    self.sc.data["needs_rerender"] = True
                items.remove(old)
            t = (f - lo) / span
            bb = [int(round(b0[j] + t * (b1[j] - b0[j]))) for j in range(4)]
            self.add_box(f, {"id": self.sc.new_id(), "label": start["label"], "bbox": bb,
                             "source": "interp", "track": track, "applied": False})
        self.anchor = None
        self.say(f"Interpoladas {span - 1} cajas entre los frames {lo} y {hi}.")

    def jump_person(self, forward: bool) -> None:
        if not self.person_starts:
            self.goto(self.idx + (10 if forward else -10) * int(round(self.fps)))
            return
        if forward:
            nxt = next((f for f in self.person_starts if f > self.idx), None)
        else:
            nxt = next((f for f in reversed(self.person_starts) if f < self.idx), None)
        if nxt is not None:
            self.goto(nxt)

    def goto(self, i: int) -> None:
        i = max(0, min(self.n - 1, int(i)))
        frame = self.reader.get(i)
        if frame is None:
            self.say(f"No se pudo leer el frame {i}")
            return
        self.idx, self.frame = i, frame
        self.seen.add(i)
        self.tb_lock = True
        try:
            self.cv2.setTrackbarPos("Frame", self.win, i)
        except Exception:
            pass
        self.tb_lock = False

    # --- dibujo
    def render(self):
        cv2 = self.cv2
        img = self.frame.copy()
        items = self.boxes()
        if self.preview:
            for b in items:
                blur_bgr(img, b["bbox"], self.params)
        vx, vy, vw, vh = self.view
        crop = img[int(vy):int(vy + vh), int(vx):int(vx + vw)]
        interp = cv2.INTER_AREA if self.zoom * self.scale < 1 else cv2.INTER_NEAREST
        disp = cv2.resize(crop, (self.dw, self.dh), interpolation=interp)
        if not self.preview:
            for b in items:
                p1 = self.to_disp(b["bbox"][0], b["bbox"][1])
                p2 = self.to_disp(b["bbox"][2], b["bbox"][3])
                color = CLASS_COLORS.get(b["label"], (0, 255, 0))
                thick = 1 if b.get("applied") else 2
                cv2.rectangle(disp, p1, p2, color, thick)
                tag = ("rostro" if b["label"] == "face" else "placa") + \
                      ({"interp": " (i)", "copia": " (c)"}.get(b.get("source"), "")) + \
                      (" OK" if b.get("applied") else "")
                cv2.putText(disp, tag, (p1[0], max(40, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, color, 1, cv2.LINE_AA)
        if self.drawing:
            cv2.rectangle(disp, self.p0, self.p1, CLASS_COLORS[self.cls], 1)
        # HUD
        t = self.idx / self.fps
        cov = len(self.seen) / self.n
        hud = (f"F {self.idx}/{self.n - 1}  {int(t // 60):02d}:{t % 60:05.2f}  | "
               f"{'rostro' if self.cls == 'face' else 'placa'}  | cajas {len(items)}  | "
               f"{'>' if self.playing else '||'} x{self.SPEEDS[self.speed_i]:g}  | "
               f"zoom x{self.zoom:g}  | visto {100 * cov:.0f}%  | "
               f"{'En revision' if self.sc.status == 'sin_revisar' else STATUS_LABELS.get(self.sc.status, self.sc.status)}"
               f"{'  | ANCLA F%d' % self.anchor[0] if self.anchor else ''}"
               f"{'  | PREVIA BLUR' if self.preview else ''}")
        cv2.rectangle(disp, (0, 0), (self.dw, 26), (25, 25, 25), -1)
        cv2.putText(disp, hud, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1,
                    cv2.LINE_AA)
        if self.show_help:
            y0 = self.dh - 18 * len(HELP_LINES) - 10
            overlay = disp.copy()
            cv2.rectangle(overlay, (0, y0 - 8), (self.dw, self.dh), (0, 0, 0), -1)
            disp = cv2.addWeighted(overlay, 0.6, disp, 0.4, 0)
            for k, line in enumerate(HELP_LINES):
                cv2.putText(disp, line, (10, y0 + 12 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (220, 220, 220), 1, cv2.LINE_AA)
        if self.message and time.time() < self.message_until:
            cv2.rectangle(disp, (0, 28), (self.dw, 54), (0, 70, 140), -1)
            cv2.putText(disp, self.message, (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return disp

    # --- guardado
    def save(self) -> None:
        self.sc.set_seen(self.seen, self.n)
        self.sc.recompute_status(self.reviewer)
        self.sc.save()

    def finish(self, action: str) -> None:
        self.sc.data["review"]["history"].append({
            "reviewer": self.reviewer, "start_utc": self.session_start, "end_utc": utc_now(),
            "action": action, "coverage": round(len(self.seen) / self.n, 4)})
        self.save()

    # --- bucle principal
    def run(self) -> str:
        cv2 = self.cv2
        flags = cv2.WINDOW_AUTOSIZE | getattr(cv2, "WINDOW_GUI_NORMAL", 0)
        cv2.namedWindow(self.win, flags)
        cv2.setMouseCallback(self.win, self.on_mouse)
        cv2.createTrackbar("Frame", self.win, 0, max(1, self.n - 1), self.on_trackbar)
        self.goto(0)
        last_step = time.time()
        print(f"Revisando {self.vp.video} ({self.n} frames). Pulsa 'h' para ayuda.", flush=True)
        try:
            while True:
                if self.pending_seek is not None:
                    target, self.pending_seek = self.pending_seek, None
                    if target != self.idx:
                        self.goto(target)
                if self.playing:
                    step = 1.0 / (self.fps * self.SPEEDS[self.speed_i])
                    if time.time() - last_step >= step:
                        last_step = time.time()
                        if self.idx >= self.n - 1:
                            self.playing = False
                        else:
                            self.goto(self.idx + 1)
                cv2.imshow(self.win, self.render())
                key = cv2.waitKeyEx(1 if self.playing else 15)
                try:
                    if cv2.getWindowProperty(self.win, cv2.WND_PROP_VISIBLE) < 1:
                        self.finish("cerrado")
                        return "salir"
                except Exception:
                    pass
                if key == -1:
                    continue
                name = KEY_ALIASES.get(key)
                ch = chr(key & 0xFF) if name is None and 0 <= (key & 0xFF) < 128 else ""
                if key & 0xFF == 27:
                    self.finish("salir")
                    return "salir"
                if ch != "m":
                    self.confirm_no_req = False
                if name == "right" or ch == "d":
                    self.playing = False
                    self.goto(self.idx + 1)
                elif name == "left" or ch == "a":
                    self.playing = False
                    self.goto(self.idx - 1)
                elif ch == "c":
                    self.goto(self.idx + int(round(self.fps)))
                elif ch == "z":
                    self.goto(self.idx - int(round(self.fps)))
                elif ch == "C":
                    self.goto(self.idx + 10 * int(round(self.fps)))
                elif ch == "Z":
                    self.goto(self.idx - 10 * int(round(self.fps)))
                elif ch == " ":
                    self.playing = not self.playing
                    last_step = time.time()
                elif ch == "]":
                    self.speed_i = min(len(self.SPEEDS) - 1, self.speed_i + 1)
                elif ch == "[":
                    self.speed_i = max(0, self.speed_i - 1)
                elif ch == "n":
                    self.jump_person(True)
                elif ch == "b":
                    self.jump_person(False)
                elif ch in CLASSES:
                    self.cls = CLASSES[ch]
                elif ch == "p":
                    self.preview = not self.preview
                elif ch == "u":
                    if self.boxes():
                        self.remove_box(self.boxes()[-1])
                elif ch == "v":
                    self.copy_previous()
                elif ch == "k":
                    if self.boxes():
                        b = self.boxes()[-1]
                        b.setdefault("track", b["id"])
                        self.anchor = (self.idx, b["id"])
                        self.say(f"Caja inicial fijada en el frame {self.idx}.")
                    else:
                        self.say("No hay cajas en este frame para fijar.")
                elif ch == "i":
                    self.interpolate()
                elif ch in ("+", "="):
                    self.set_zoom(self.zoom * 1.5)
                elif ch == "-":
                    self.set_zoom(self.zoom / 1.5)
                elif ch == "0":
                    self.set_zoom(1.0)
                elif ch == "h":
                    self.show_help = not self.show_help
                elif ch == "s":
                    self.save()
                    self.say("Guardado.")
                elif ch == "q":
                    self.finish("guardar_salir")
                    return "guardado"
                elif ch == "m":
                    if self.sc.count_boxes():
                        self.say("Hay cajas marcadas: no puede ser 'No requiere'.")
                    elif len(self.seen) / self.n < COVERAGE_MIN and not self.confirm_no_req:
                        self.confirm_no_req = True
                        self.say(f"Solo has visto el {100 * len(self.seen) / self.n:.0f}% del "
                                 "video. Pulsa 'm' otra vez para confirmar.", 6)
                    else:
                        self.finish("no_requiere")
                        mark_no_requiere(self.vp.video, self.reviewer, force=True)
                        return "no_requiere"
        finally:
            self.reader.close()
            cv2.destroyAllWindows()


# --------------------------------------------------------------------------- #
# Estado del repositorio local (+ listado remoto en cache)
# --------------------------------------------------------------------------- #
def remote_cache_path(repo_id: str, revision: str) -> Path:
    return CONFIG_DIR / f"remoto_{slug(repo_id)}_{slug(revision)}.json"


def load_remote_files(repo_id: str, revision: str) -> list[str]:
    try:
        return json.loads(remote_cache_path(repo_id, revision).read_text(encoding="utf-8"))["files"]
    except Exception:
        return []


def refresh_remote_files(repo_id: str, revision: str) -> list[str]:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise EodavError("Falta huggingface_hub: python -m pip install huggingface_hub") from exc
    files = HfApi().list_repo_files(repo_id, repo_type="dataset", revision=revision)
    files = [f for f in files if f.startswith("sessions/")]
    atomic_write_text(remote_cache_path(repo_id, revision),
                      json.dumps({"date_utc": utc_now(), "files": files}))
    return files


CAM_RE = re.compile(r"^sessions/([^/]+)/segments/([^/]+)/(videos|annotations)/([^/]+)$")


def scan_repo(repo: Path, remote_files: list[str] | None = None) -> dict:
    """{sesion: {segmento: {camara: dict}}}"""
    tree: dict = {}

    def cam_entry(s, g, c):
        return tree.setdefault(s, {}).setdefault(g, {}).setdefault(c, {
            "video": None, "remote_video": False, "remote_annotations": False})

    sessions = repo / "sessions"
    if sessions.is_dir():
        for sdir in sorted(p for p in sessions.iterdir() if p.is_dir()):
            segs = sdir / "segments"
            if not segs.is_dir():
                continue
            for gdir in sorted(p for p in segs.iterdir() if p.is_dir()):
                tree.setdefault(sdir.name, {}).setdefault(gdir.name, {})
                for mp4 in sorted((gdir / "videos").glob("*.mp4")):
                    cam_entry(sdir.name, gdir.name, mp4.stem)["video"] = mp4
                for js in sorted((gdir / "annotations").glob("*.json")):
                    cam = js.name[:-len(SIDECAR_SUFFIX)] if js.name.endswith(SIDECAR_SUFFIX) \
                        else js.stem
                    cam_entry(sdir.name, gdir.name, cam)
    for f in remote_files or []:
        m = CAM_RE.match(f)
        if not m or f.endswith(SIDECAR_SUFFIX):
            continue
        s, g, kind, name = m.groups()
        if kind == "videos" and name.endswith(".mp4"):
            cam_entry(s, g, name[:-4])["remote_video"] = True
        elif kind == "annotations" and name.endswith(".json"):
            cam_entry(s, g, name[:-5])["remote_annotations"] = True

    for s, segs in tree.items():
        for g, cams in segs.items():
            gdir = repo / "sessions" / s / "segments" / g
            for c, e in cams.items():
                video = gdir / "videos" / f"{c}.mp4"
                e["video_path"] = video
                e["local"] = video.is_file()
                e["size"] = video.stat().st_size if e["local"] else None
                sc_path = gdir / "annotations" / f"{c}{SIDECAR_SUFFIX}"
                e["status"], e["boxes"], e["coverage"], e["reviewer"] = "sin_revisar", 0, 0.0, ""
                if sc_path.is_file():
                    try:
                        sc = Sidecar(sc_path)
                        e.update(status=sc.status, boxes=sc.count_boxes(),
                                 coverage=sc.coverage(), reviewer=sc.data.get("reviewer") or "")
                    except Exception:
                        e["status"] = "error_json"
                e["backup"] = (gdir / "videos" / BACKUP_DIRNAME / f"{c}.mp4").is_file()
    return tree


def segment_status(cams: dict) -> str:
    st = [c["status"] for c in cams.values()]
    if not st:
        return "-"
    if all(s in ("anonimizado", "no_requiere") for s in st):
        return "Cerrado"
    if any(s != "sin_revisar" for s in st):
        return "En progreso"
    return "Pendiente"


# --------------------------------------------------------------------------- #
# Hugging Face: descarga selectiva y subida
# --------------------------------------------------------------------------- #
def download_segment(repo: Path, session: str, segment: str, repo_id: str, revision: str,
                     log=print) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise EodavError("Falta huggingface_hub: python -m pip install huggingface_hub") from exc
    files = load_remote_files(repo_id, revision) or refresh_remote_files(repo_id, revision)
    prefix = f"sessions/{session}/segments/{segment}/"
    wanted = [f for f in files if f.startswith(prefix)
              and (f.startswith(prefix + "videos/") and f.endswith(".mp4")
                   or f.startswith(prefix + "annotations/") and f.endswith(".json"))]
    if not wanted:
        raise EodavError(f"No hay MP4/JSON remotos para {prefix} en la rama {revision}")
    for f in wanted:
        local = repo / f
        if local.is_file() and local.stat().st_size > 1024:
            log(f"  ya existe, se conserva: {f}")
            continue
        log(f"  descargando {f} ...")
        hf_hub_download(repo_id=repo_id, filename=f, repo_type="dataset", revision=revision,
                        local_dir=str(repo))
    log(f"[OK] Segmento {session}/{segment} descargado.")


def upload_plan(repo: Path, session: str, segment: str, reviewer: str) -> list[tuple[Path, str]]:
    gdir = repo / "sessions" / session / "segments" / segment
    plan: list[tuple[Path, str]] = []
    for sc_path in sorted((gdir / "annotations").glob(f"*{SIDECAR_SUFFIX}")):
        sc = Sidecar(sc_path)
        if sc.status not in ("anonimizado", "no_requiere"):
            continue
        plan.append((sc_path, sc_path.relative_to(repo).as_posix()))
        if sc.status == "anonimizado":
            video = gdir / "videos" / sc_path.name.replace(SIDECAR_SUFFIX, ".mp4")
            if video.is_file():
                plan.append((video, video.relative_to(repo).as_posix()))
    manifest = repo / MANIFEST_DIR / f"revisor_{slug(reviewer or 'sin_nombre')}.csv"
    if plan and manifest.is_file():
        plan.append((manifest, manifest.relative_to(repo).as_posix()))
    return plan


HF_LOGIN_HELP = ("Inicia sesion con el boton 'Cuenta HF' de la herramienta, o en la terminal "
                 "con:  hf auth login   (versiones antiguas: huggingface-cli login). "
                 "Crea el token en https://huggingface.co/settings/tokens con permiso 'Write'.")


def hf_account_status(repo_id: str) -> dict:
    """Comprueba la sesion de Hugging Face y los permisos sobre el dataset.

    Devuelve: logged, user, token_role, org_role, can_push (True/False/None=desconocido),
    can_pr y un mensaje en espanol.
    """
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise EodavError("Falta huggingface_hub: python -m pip install huggingface_hub") from exc
    st = {"logged": False, "user": None, "token_role": None, "org_role": None,
          "can_push": False, "can_pr": False, "msg": ""}
    try:
        who = HfApi().whoami()
    except Exception as exc:  # sin token, token invalido o expirado
        text = str(exc)
        st["msg"] = ("No hay una sesion valida de Hugging Face"
                     + (" (el token guardado es invalido o expiro)" if "401" in text else "")
                     + ". " + HF_LOGIN_HELP)
        return st
    namespace = repo_id.split("/")[0]
    st["logged"], st["user"] = True, who.get("name")
    token = (who.get("auth") or {}).get("accessToken") or {}
    st["token_role"] = token.get("role")
    for org in who.get("orgs") or []:
        if org.get("name") == namespace:
            st["org_role"] = org.get("roleInOrg")
    if st["token_role"] == "read":
        st["msg"] = (f"Sesion iniciada como '{st['user']}', pero el token es de SOLO LECTURA: "
                     "no permite subir. Crea un token 'Write' e inicia sesion de nuevo.")
        return st
    st["can_pr"] = True
    if st["user"] == namespace or st["org_role"] in ("admin", "write"):
        st["can_push"] = True
        st["msg"] = (f"Sesion: {st['user']} | rol en {namespace}: {st['org_role'] or 'propietario'}"
                     " | puede subir directamente a la rama.")
    elif st["token_role"] == "fineGrained":
        st["can_push"] = None
        st["msg"] = (f"Sesion: {st['user']} | token de permisos detallados (fine-grained): "
                     f"la subida directa depende de lo configurado en el token.")
    else:
        st["msg"] = (f"Sesion: {st['user']} | rol en {namespace}: "
                     f"{st['org_role'] or 'no es miembro'}. No tiene permiso de escritura: "
                     "la subida se enviara como Pull Request para que un administrador la "
                     f"apruebe (o pide que te den rol 'write' en la organizacion {namespace}).")
    return st


def hf_login(token: str) -> dict:
    """Guarda el token con el mecanismo estandar de huggingface_hub y lo valida."""
    try:
        from huggingface_hub import login
    except ImportError as exc:
        raise EodavError("Falta huggingface_hub: python -m pip install huggingface_hub") from exc
    token = (token or "").strip()
    if not token.startswith("hf_"):
        raise EodavError("El token de Hugging Face debe empezar por 'hf_'.")
    try:
        login(token=token, add_to_git_credential=False)
    except Exception as exc:
        raise EodavError(f"Hugging Face rechazo el token: {exc}") from exc


def hf_logout() -> None:
    try:
        from huggingface_hub import logout
        logout()
    except Exception:
        pass


def _hf_error_message(exc: Exception, repo_id: str, revision: str) -> str:
    text = str(exc)
    code = getattr(getattr(exc, "response", None), "status_code", None)
    if code == 401 or "401" in text:
        return "Hugging Face rechazo la autenticacion (401). " + HF_LOGIN_HELP
    if code == 403 or "403" in text:
        return (f"Sin permiso de escritura en {repo_id} (403). Vuelve a intentarlo como Pull "
                f"Request o pide rol 'write' en la organizacion.")
    if code == 404 or "404" in text:
        return (f"No se encontro {repo_id} o la rama '{revision}' (404). Revisa el nombre del "
                "dataset y de la rama; si el dataset es privado, tambien la sesion.")
    return f"Error de Hugging Face: {text[-800:]}"


def upload_segment(repo: Path, session: str, segment: str, reviewer: str, repo_id: str,
                   revision: str, create_pr: bool = False, log=print) -> None:
    try:
        from huggingface_hub import CommitOperationAdd, HfApi
    except ImportError as exc:
        raise EodavError("Falta huggingface_hub: python -m pip install huggingface_hub") from exc
    plan = upload_plan(repo, session, segment, reviewer)
    if not plan:
        raise EodavError("No hay videos cerrados (anonimizado / no requiere) en este segmento.")
    # Comprobacion previa: no empezar a subir GB si la sesion o los permisos fallan
    st = hf_account_status(repo_id)
    log(st["msg"])
    if not st["logged"] or not st["can_pr"]:
        raise EodavError("Subida cancelada: " + st["msg"])
    if st["can_push"] is False and not create_pr:
        create_pr = True
        log("  -> se creara un Pull Request en lugar de un commit directo.")
    ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(p)) for p, rel in plan]
    total = 0
    for p, rel in plan:
        total += p.stat().st_size
        log(f"  + {rel} ({human_size(p.stat().st_size)})")
    log(f"Subiendo {human_size(total)} a {repo_id}@{revision}"
        f"{' (Pull Request)' if create_pr else ''}. Puede tardar varios minutos...")
    try:
        info = HfApi().create_commit(
            repo_id=repo_id, repo_type="dataset", revision=revision, operations=ops,
            create_pr=create_pr,
            commit_message=f"Revision manual de anonimizacion: {session}/{segment} ({reviewer})")
    except Exception as exc:
        raise EodavError(_hf_error_message(exc, repo_id, revision)) from exc
    url = getattr(info, "pr_url", None) or getattr(info, "commit_url", info)
    log(f"[OK] {'Pull Request creado' if create_pr else 'Subido'}: {url}")


def free_segment(repo: Path, session: str, segment: str, log=print) -> None:
    gdir = repo / "sessions" / session / "segments" / segment
    cams = scan_repo(repo).get(session, {}).get(segment, {})
    open_ = [c for c, e in cams.items() if e["status"] not in ("anonimizado", "no_requiere")]
    if open_:
        raise EodavError(f"Hay camaras sin cerrar: {', '.join(open_)}")
    freed = 0
    for mp4 in list((gdir / "videos").glob("*.mp4")) + \
            list((gdir / "videos" / BACKUP_DIRNAME).glob("*.mp4")):
        freed += mp4.stat().st_size
        mp4.unlink()
        log(f"  borrado {mp4.relative_to(repo)}")
    log(f"[OK] Liberados {human_size(freed)}. Las anotaciones se conservan.")


# --------------------------------------------------------------------------- #
# Interfaz grafica (Tkinter)
# --------------------------------------------------------------------------- #
def run_gui() -> None:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError:
        raise EodavError("Tkinter no esta disponible. Ubuntu: sudo apt install python3-tk")

    cfg = load_config()
    script = Path(__file__).resolve()

    class App(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title(f"EOD-AV - Revision manual de anonimizacion  v{TOOL_VERSION}")
            self.geometry("1180x760")
            self.minsize(900, 560)
            self.queue: queue.Queue = queue.Queue()
            self.busy = False
            self.items: dict[str, tuple] = {}
            self.tree_data: dict = {}

            top = ttk.Frame(self, padding=6)
            top.pack(fill="x")
            self.v_repo = tk.StringVar(value=cfg.get("repo", ""))
            self.v_rev = tk.StringVar(value=cfg.get("revisor", ""))
            self.v_branch = tk.StringVar(value=cfg.get("revision", REVISION_DEFAULT))
            self.v_repo_id = tk.StringVar(value=cfg.get("repo_id", REPO_ID_DEFAULT))
            self.v_backup = tk.BooleanVar(value=bool(cfg.get("respaldo", True)))
            ttk.Label(top, text="Repositorio local EOD-AV:").grid(row=0, column=0, sticky="w")
            ttk.Entry(top, textvariable=self.v_repo, width=60).grid(row=0, column=1, sticky="we")
            ttk.Button(top, text="Examinar...", command=self.pick_repo).grid(row=0, column=2,
                                                                            padx=4)
            ttk.Label(top, text="Revisor:").grid(row=0, column=3, sticky="e")
            ttk.Entry(top, textvariable=self.v_rev, width=16).grid(row=0, column=4, padx=4)
            ttk.Label(top, text="Dataset HF:").grid(row=1, column=0, sticky="w")
            ttk.Entry(top, textvariable=self.v_repo_id, width=30).grid(row=1, column=1,
                                                                        sticky="w")
            ttk.Label(top, text="Rama:").grid(row=1, column=3, sticky="e")
            ttk.Entry(top, textvariable=self.v_branch, width=16).grid(row=1, column=4, padx=4)
            ttk.Checkbutton(top, text="Conservar respaldo del original",
                            variable=self.v_backup).grid(row=1, column=2, sticky="w")
            top.columnconfigure(1, weight=1)

            bar = ttk.Frame(self, padding=(6, 0))
            bar.pack(fill="x")
            buttons = [
                ("Actualizar", self.refresh),
                ("Listar remoto (HF)", self.list_remote),
                ("Descargar segmento", self.download),
                ("Revisar camara", self.review),
                ("Renderizar", self.render),
                ("Marcar 'No requiere'", self.no_requiere),
                ("Diagnosticar renders", self.diagnose),
                ("Cuenta HF", self.account),
                ("Subir segmento a HF", self.upload),
                ("Liberar espacio", self.free),
                ("Abrir carpeta", self.open_folder),
            ]
            self.btns = []
            for text, cmd in buttons:
                b = ttk.Button(bar, text=text, command=cmd)
                b.pack(side="left", padx=2, pady=4)
                self.btns.append(b)

            pane = ttk.PanedWindow(self, orient="vertical")
            pane.pack(fill="both", expand=True, padx=6, pady=4)
            frame_tree = ttk.Frame(pane)
            cols = ("estado", "video", "cajas", "visto", "revisor", "respaldo")
            self.tree = ttk.Treeview(frame_tree, columns=cols, selectmode="browse")
            self.tree.heading("#0", text="Sesion / segmento / camara")
            self.tree.column("#0", width=420)
            for c, w, t in zip(cols, (150, 150, 70, 70, 120, 80),
                               ("Estado", "Video local", "Cajas", "Visto", "Revisor",
                                "Respaldo")):
                self.tree.heading(c, text=t)
                self.tree.column(c, width=w, anchor="center")
            sb = ttk.Scrollbar(frame_tree, orient="vertical", command=self.tree.yview)
            self.tree.configure(yscrollcommand=sb.set)
            self.tree.pack(side="left", fill="both", expand=True)
            sb.pack(side="right", fill="y")
            self.tree.bind("<Double-1>", lambda e: self.review())
            self.tree.tag_configure("anonimizado", foreground="#1b7f2a")
            self.tree.tag_configure("no_requiere", foreground="#1b5f9f")
            self.tree.tag_configure("pendiente_render", foreground="#b35900")
            self.tree.tag_configure("en_progreso", foreground="#8a6d00")
            self.tree.tag_configure("remoto", foreground="#888888")
            pane.add(frame_tree, weight=3)

            frame_log = ttk.Frame(pane)
            self.log_box = tk.Text(frame_log, height=10, wrap="word", font=("Courier", 9))
            sb2 = ttk.Scrollbar(frame_log, orient="vertical", command=self.log_box.yview)
            self.log_box.configure(yscrollcommand=sb2.set)
            self.log_box.pack(side="left", fill="both", expand=True)
            sb2.pack(side="right", fill="y")
            pane.add(frame_log, weight=1)
            self.status = tk.StringVar(value="Listo")
            ttk.Label(self, textvariable=self.status, relief="sunken",
                      padding=3).pack(fill="x", side="bottom")

            self.protocol("WM_DELETE_WINDOW", self.on_close)
            self.after(100, self.poll)
            if self.v_repo.get():
                self.refresh()
            try:
                require_ffmpeg()
            except EodavError as exc:
                self.log(f"[AVISO] {exc}")

        # ---- utilidades
        def log(self, text: str) -> None:
            self.log_box.insert("end", text.rstrip() + "\n")
            self.log_box.see("end")

        def persist(self) -> None:
            cfg.update(repo=self.v_repo.get().strip(), revisor=self.v_rev.get().strip(),
                       revision=self.v_branch.get().strip() or REVISION_DEFAULT,
                       repo_id=self.v_repo_id.get().strip() or REPO_ID_DEFAULT,
                       respaldo=bool(self.v_backup.get()))
            save_config(cfg)

        def repo(self) -> Path | None:
            p = Path(self.v_repo.get().strip()) if self.v_repo.get().strip() else None
            if p is None or not (p / "sessions").is_dir():
                messagebox.showerror("Repositorio", "Selecciona la carpeta EOD-AV "
                                     "(la que contiene 'sessions').")
                return None
            return p

        def reviewer(self) -> str | None:
            r = self.v_rev.get().strip()
            if not r:
                messagebox.showwarning("Revisor", "Escribe tu nombre de revisor.")
                return None
            return r

        def pick_repo(self) -> None:
            d = filedialog.askdirectory(title="Carpeta del repositorio EOD-AV")
            if d:
                root = find_repo_root(Path(d)) or Path(d)
                self.v_repo.set(str(root))
                self.refresh()

        def selection(self):
            sel = self.tree.selection()
            return self.items.get(sel[0]) if sel else None

        def sel_segment(self):
            s = self.selection()
            if not s:
                messagebox.showinfo("Seleccion", "Selecciona un segmento o una camara.")
                return None
            if s[0] == "session":
                messagebox.showinfo("Seleccion", "Selecciona un segmento (no la sesion).")
                return None
            return s[1], s[2]

        def sel_camera(self):
            s = self.selection()
            if not s or s[0] != "camera":
                messagebox.showinfo("Seleccion", "Selecciona una camara.")
                return None
            return s

        # ---- arbol
        def refresh(self) -> None:
            repo = self.repo()
            if repo is None:
                return
            self.persist()
            opened = {self.items[i][1:3] for i in self.items
                      if self.tree.exists(i) and self.tree.item(i, "open")}
            sel = self.selection()
            self.tree.delete(*self.tree.get_children())
            self.items.clear()
            remote = load_remote_files(self.v_repo_id.get(), self.v_branch.get())
            self.tree_data = scan_repo(repo, remote)
            totals = Counter()
            for s, segs in sorted(self.tree_data.items()):
                sid = self.tree.insert("", "end", text=s, open=True)
                self.items[sid] = ("session", s, None)
                for g, cams in sorted(segs.items()):
                    st = segment_status(cams)
                    gid = self.tree.insert(sid, "end", text=f"segmento {g}",
                                           values=(st, "", "", "", "", ""),
                                           open=(s, g) in opened)
                    self.items[gid] = ("segment", s, g)
                    for c, e in sorted(cams.items()):
                        totals[e["status"]] += 1
                        local = human_size(e["size"]) if e["local"] else (
                            "remoto" if e["remote_video"] else "-")
                        tag = e["status"] if e["local"] or e["status"] != "sin_revisar" \
                            else "remoto"
                        cid = self.tree.insert(gid, "end", text=c, tags=(tag,), values=(
                            STATUS_LABELS.get(e["status"], e["status"]), local,
                            e["boxes"] or "", f"{100 * e['coverage']:.0f}%" if e["coverage"]
                            else "", e["reviewer"], "si" if e["backup"] else ""))
                        self.items[cid] = ("camera", s, g, c, e)
                        if sel and sel[:4] == ("camera", s, g, c):
                            self.tree.selection_set(cid)
                            self.tree.see(cid)
            self.status.set("  |  ".join(f"{STATUS_LABELS.get(k, k)}: {v}"
                                         for k, v in totals.items()) or "Sin videos")

        # ---- tareas en segundo plano
        def set_busy(self, busy: bool, text: str = "") -> None:
            self.busy = busy
            for b in self.btns:
                b.state(["disabled"] if busy else ["!disabled"])
            self.status.set(text or ("Trabajando..." if busy else "Listo"))

        def run_subprocess(self, args: list[str], title: str, on_done=None) -> None:
            if self.busy:
                return
            self.persist()
            self.set_busy(True, title)
            self.log(f"\n=== {title} ===")
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            cmd = [sys.executable, "-u", str(script)] + args

            def worker():
                try:
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            env=env)
                    for line in iter(proc.stdout.readline, b""):
                        self.queue.put(("log", line.decode("utf-8", "replace")))
                    code = proc.wait()
                except Exception as exc:
                    self.queue.put(("log", f"[ERROR] {exc}"))
                    code = 1
                self.queue.put(("done", (code, on_done)))

            threading.Thread(target=worker, daemon=True).start()

        def run_inprocess(self, fn, title: str) -> None:
            if self.busy:
                return
            self.persist()
            self.set_busy(True, title)
            self.log(f"\n=== {title} ===")

            def worker():
                code = 0
                try:
                    fn(lambda t: self.queue.put(("log", t)))
                except Exception as exc:
                    self.queue.put(("log", f"[ERROR] {exc}"))
                    code = 1
                self.queue.put(("done", (code, None)))

            threading.Thread(target=worker, daemon=True).start()

        def poll(self) -> None:
            try:
                while True:
                    kind, payload = self.queue.get_nowait()
                    if kind == "log":
                        self.log(payload)
                    elif kind == "done":
                        code, cb = payload
                        self.set_busy(False, "Listo" if code == 0 else "Termino con errores")
                        self.refresh()
                        if cb:
                            cb(code)
            except queue.Empty:
                pass
            self.after(100, self.poll)

        # ---- acciones
        def list_remote(self) -> None:
            if self.repo() is None:
                return
            rid, rev = self.v_repo_id.get(), self.v_branch.get()

            def job(log):
                files = refresh_remote_files(rid, rev)
                log(f"[OK] {len(files)} archivos en sessions/ de {rid}@{rev}")
            self.run_inprocess(job, f"Listando {rid} ({rev})")

        def download(self) -> None:
            repo, seg = self.repo(), self.sel_segment()
            if repo is None or seg is None:
                return
            rid, rev = self.v_repo_id.get(), self.v_branch.get()
            self.run_inprocess(lambda log: download_segment(repo, seg[0], seg[1], rid, rev, log),
                               f"Descargando {seg[0]}/{seg[1]}")

        def review(self) -> None:
            cam, rev = self.sel_camera(), None
            if cam is None:
                return
            rev = self.reviewer()
            if rev is None:
                return
            e = cam[4]
            if not e["local"]:
                messagebox.showinfo("Video", "El video no esta descargado. Usa "
                                    "'Descargar segmento'.")
                return
            video = e["video_path"]

            def after(code):
                st = Sidecar(VideoPaths(video).sidecar).status
                if code == 0 and st == "pendiente_render" and messagebox.askyesno(
                        "Renderizar", "Hay cajas nuevas sin aplicar. Renderizar ahora?"):
                    self.render()

            self.run_subprocess(["revisar", "--video", str(video), "--revisor", rev,
                                 "--max-width", str(cfg.get("max_width", 1280))],
                                f"Revisando {cam[3]}", after)

        def render(self) -> None:
            cam = self.sel_camera()
            rev = self.reviewer() if cam else None
            if cam is None or rev is None:
                return
            args = ["renderizar", "--video", str(cam[4]["video_path"]), "--revisor", rev]
            if not self.v_backup.get():
                args.append("--sin-respaldo")
            self.run_subprocess(args, f"Renderizando {cam[3]}")

        def no_requiere(self) -> None:
            cam = self.sel_camera()
            rev = self.reviewer() if cam else None
            if cam is None or rev is None:
                return
            e = cam[4]
            if e["boxes"]:
                messagebox.showerror("No requiere", "Esta camara tiene cajas manuales.")
                return
            args = ["no-requiere", "--video", str(e["video_path"]), "--revisor", rev]
            if e["coverage"] < COVERAGE_MIN:
                if not messagebox.askyesno(
                        "Confirmar", f"Solo se ha visto el {100 * e['coverage']:.0f}% del "
                        "video en el visor. Marcar igualmente como 'No requiere'?"):
                    return
                args.append("--forzar")
            self.run_subprocess(args, f"Marcando {cam[3]} como 'No requiere'")

        def diagnose(self) -> None:
            repo = self.repo()
            if repo is None:
                return
            args = ["diagnosticar", "--repo", str(repo)]
            if messagebox.askyesno("Diagnosticar", "Revisar el reloj interno de todos los "
                                   "videos ya renderizados.\n\nReparar automaticamente los "
                                   "afectados?"):
                rev = self.reviewer()
                if rev is None:
                    return
                args += ["--reparar", "--revisor", rev]
            self.run_subprocess(args, "Diagnosticando renders")

        def account(self, after_login=None) -> None:
            rid = self.v_repo_id.get().strip() or REPO_ID_DEFAULT
            try:
                st = hf_account_status(rid)
            except EodavError as exc:
                messagebox.showerror("Cuenta HF", str(exc))
                return
            win = tk.Toplevel(self)
            win.title("Cuenta de Hugging Face")
            win.transient(self)
            win.resizable(False, False)
            frm = ttk.Frame(win, padding=12)
            frm.pack(fill="both", expand=True)
            ttk.Label(frm, text=st["msg"], wraplength=460, justify="left").pack(anchor="w")
            ttk.Separator(frm).pack(fill="x", pady=8)
            ttk.Label(frm, text="Token de acceso (hf_..., permiso 'Write'):").pack(anchor="w")
            v_tok = tk.StringVar()
            ent = ttk.Entry(frm, textvariable=v_tok, show="*", width=56)
            ent.pack(anchor="w", pady=4)
            ent.focus_set()
            ttk.Label(frm, text="Se guarda con el mecanismo estandar de huggingface_hub "
                      "(carpeta ~/.cache/huggingface), no en esta herramienta.",
                      wraplength=460, foreground="#666").pack(anchor="w")
            btns = ttk.Frame(frm)
            btns.pack(fill="x", pady=(10, 0))

            def do_login():
                try:
                    hf_login(v_tok.get())
                    new = hf_account_status(rid)
                except EodavError as exc:
                    messagebox.showerror("Cuenta HF", str(exc), parent=win)
                    return
                v_tok.set("")
                win.destroy()
                self.log(f"[HF] {new['msg']}")
                messagebox.showinfo("Cuenta HF", new["msg"])
                if after_login and new["logged"] and new["can_pr"]:
                    after_login()

            def do_logout():
                hf_logout()
                win.destroy()
                self.log("[HF] Sesion cerrada.")

            ttk.Button(btns, text="Iniciar sesion", command=do_login).pack(side="left")
            if st["logged"]:
                ttk.Button(btns, text="Cerrar sesion", command=do_logout).pack(side="left",
                                                                              padx=6)
            ttk.Button(btns, text="Cancelar", command=win.destroy).pack(side="right")
            ent.bind("<Return>", lambda e: do_login())

        def upload(self) -> None:
            repo, seg = self.repo(), self.sel_segment()
            rev = self.reviewer() if seg else None
            if repo is None or seg is None or rev is None:
                return
            plan = upload_plan(repo, seg[0], seg[1], rev)
            if not plan:
                messagebox.showinfo("Subir", "No hay camaras cerradas en este segmento.")
                return
            rid, branch = self.v_repo_id.get(), self.v_branch.get()
            try:
                st = hf_account_status(rid)
            except EodavError as exc:
                messagebox.showerror("Subir", str(exc))
                return
            if not st["logged"] or not st["can_pr"]:
                messagebox.showwarning("Subir", st["msg"])
                self.account(after_login=self.upload)
                return
            listing = "\n".join(f"  {rel}  ({human_size(p.stat().st_size)})" for p, rel in plan)
            if st["can_push"] is False:
                if not messagebox.askyesno(
                        "Confirmar Pull Request",
                        f"{st['msg']}\n\nSe abrira un Pull Request en {rid} (rama {branch}) "
                        f"con:\n\n{listing}\n\nContinuar?"):
                    return
                pr = True
            else:
                if not messagebox.askyesno(
                        "Confirmar subida",
                        f"{st['msg']}\n\nSe subira a {rid} (rama {branch}) en un solo "
                        f"commit:\n\n{listing}\n\nContinuar?"):
                    return
                pr = messagebox.askyesno("Pull request", "Crear como Pull Request en lugar "
                                         "de commit directo?")
            self.run_inprocess(lambda log: upload_segment(repo, seg[0], seg[1], rev, rid,
                                                          branch, pr, log),
                               f"Subiendo {seg[0]}/{seg[1]}")

        def free(self) -> None:
            repo, seg = self.repo(), self.sel_segment()
            if repo is None or seg is None:
                return
            if not messagebox.askyesno(
                    "Liberar espacio", f"Se borraran los MP4 locales (y respaldos) de "
                    f"{seg[0]}/{seg[1]}.\nHazlo solo despues de subir los resultados.\n"
                    "Las anotaciones se conservan. Continuar?"):
                return
            self.run_inprocess(lambda log: free_segment(repo, seg[0], seg[1], log),
                               f"Liberando {seg[0]}/{seg[1]}")

        def open_folder(self) -> None:
            repo, s = self.repo(), self.selection()
            if repo is None:
                return
            path = repo
            if s and s[0] == "session":
                path = repo / "sessions" / s[1]
            elif s:
                path = repo / "sessions" / s[1] / "segments" / s[2]
            if IS_WIN:
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", str(path)])

        def on_close(self) -> None:
            if self.busy and not messagebox.askyesno("Salir", "Hay una tarea en curso. "
                                                     "Salir de todos modos?"):
                return
            self.persist()
            self.destroy()

    App().mainloop()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def print_status(repo: Path) -> None:
    tree = scan_repo(repo)
    print(f"{'sesion/segmento/camara':62} {'estado':18} {'video':>10} {'cajas':>6} {'visto':>6}")
    for s, segs in sorted(tree.items()):
        for g, cams in sorted(segs.items()):
            for c, e in sorted(cams.items()):
                name = f"{s}/{g}/{c}"
                cov = f"{100 * e['coverage']:.0f}%" if e["coverage"] else ""
                print(f"{name:62} {STATUS_LABELS.get(e['status'], e['status']):18} "
                      f"{human_size(e['size']):>10} {e['boxes'] or '':>6} {cov:>6}")


def diagnose_repo(repo: Path, log=print) -> list[Path]:
    """Busca videos renderizados con versiones anteriores a la 1.0.2: reloj interno
    MPEG-4 roto (v1.0.0) o encabezado VOL incompatible (v1.0.0 y v1.0.1)."""
    broken: list[Path] = []
    for s, segs in sorted(scan_repo(repo).items()):
        for g, cams in sorted(segs.items()):
            for c, e in sorted(cams.items()):
                if not e["local"]:
                    continue
                sc_path = VideoPaths(e["video_path"]).sidecar
                if not sc_path.is_file() or not Sidecar(sc_path).data.get("render"):
                    continue
                video = e["video_path"]
                bad = clock_bad_frames(video, VideoInfo(video))
                legacy = legacy_render_frames(Sidecar(sc_path))
                tag = f"{s}/{g}/{c}"
                if bad or legacy:
                    broken.append(video)
                    why = []
                    if bad:
                        why.append(f"{len(bad)} frames con reloj incorrecto")
                    if legacy:
                        why.append(f"{len(legacy)} frames de un render anterior a v1.0.2 "
                                   "(cortes en el reproductor de Windows)")
                    log(f"  [REPARAR] {tag}: " + "; ".join(why))
                else:
                    log(f"  [OK] {tag}")
    log(f"{len(broken)} video(s) a reparar. Seleccionalos y pulsa 'Renderizar' "
        "(o usa: renderizar --video ...).")
    return broken


def main() -> int:
    setup_stdio()
    cfg = load_config()
    p = argparse.ArgumentParser(description="EOD-AV: revision y anonimizacion manual por lotes")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("gui", help="Abrir el lanzador grafico")

    a = sub.add_parser("revisar", help="Visor para revisar un video y marcar cajas")
    a.add_argument("--video", type=Path, required=True)
    a.add_argument("--revisor", default=cfg.get("revisor") or "")
    a.add_argument("--max-width", type=int, default=int(cfg.get("max_width", 1280)))

    r = sub.add_parser("renderizar", help="Aplicar cajas (render quirurgico + verificacion)")
    r.add_argument("--video", type=Path, required=True)
    r.add_argument("--revisor", default=cfg.get("revisor") or "")
    r.add_argument("--sin-respaldo", action="store_true",
                   help="No conservar copia del MP4 original")
    r.add_argument("--verificacion-rapida", action="store_true",
                   help="Omitir la decodificacion completa del resultado")

    nr = sub.add_parser("no-requiere", help="Marcar un video como sin cambios")
    nr.add_argument("--video", type=Path, required=True)
    nr.add_argument("--revisor", default=cfg.get("revisor") or "")
    nr.add_argument("--forzar", action="store_true")

    dg = sub.add_parser("diagnosticar", help="Detectar videos renderizados con reloj roto")
    dg.add_argument("--repo", type=Path, default=Path(cfg.get("repo") or "."))
    dg.add_argument("--reparar", action="store_true", help="Re-renderizar los afectados")
    dg.add_argument("--revisor", default=cfg.get("revisor") or "")

    cu = sub.add_parser("cuenta", help="Ver o iniciar la sesion de Hugging Face")
    cu.add_argument("--repo-id", default=cfg.get("repo_id", REPO_ID_DEFAULT))
    cu.add_argument("--login", action="store_true", help="Pedir un token e iniciar sesion")
    cu.add_argument("--logout", action="store_true", help="Cerrar la sesion")

    e = sub.add_parser("estado", help="Estado del repositorio local")
    e.add_argument("--repo", type=Path, default=Path(cfg.get("repo") or "."))

    for name, hlp in (("descargar", "Descargar MP4/JSON de un segmento"),
                      ("subir", "Subir resultados de un segmento"),
                      ("liberar", "Borrar MP4 locales de un segmento cerrado")):
        x = sub.add_parser(name, help=hlp)
        x.add_argument("--repo", type=Path, default=Path(cfg.get("repo") or "."))
        x.add_argument("--sesion", required=True)
        x.add_argument("--segmento", required=True)
        x.add_argument("--repo-id", default=cfg.get("repo_id", REPO_ID_DEFAULT))
        x.add_argument("--rama", default=cfg.get("revision", REVISION_DEFAULT))
        x.add_argument("--revisor", default=cfg.get("revisor") or "")
        if name in ("subir", "liberar"):
            x.add_argument("--si", action="store_true", help="Confirmar la operacion")
        if name == "subir":
            x.add_argument("--pr", action="store_true", help="Crear Pull Request")

    args = p.parse_args()
    try:
        if args.cmd in (None, "gui"):
            run_gui()
        elif args.cmd == "revisar":
            if not args.revisor:
                raise EodavError("Indica --revisor")
            result = ReviewWindow(args.video, args.revisor, args.max_width).run()
            print(f"Visor cerrado: {result}")
        elif args.cmd == "renderizar":
            render_video(args.video, keep_backup=not args.sin_respaldo,
                         reviewer=args.revisor or None,
                         full_decode_check=not args.verificacion_rapida)
        elif args.cmd == "no-requiere":
            if not args.revisor:
                raise EodavError("Indica --revisor")
            mark_no_requiere(args.video, args.revisor, force=args.forzar)
        elif args.cmd == "diagnosticar":
            for video in diagnose_repo(args.repo):
                if args.reparar:
                    print(f"\n=== Reparando {video.name} ===")
                    render_video(video, reviewer=args.revisor or None)
        elif args.cmd == "cuenta":
            if args.logout:
                hf_logout()
                print("Sesion cerrada.")
            if args.login:
                import getpass
                hf_login(getpass.getpass("Token de Hugging Face (no se muestra): "))
            print(hf_account_status(args.repo_id)["msg"])
        elif args.cmd == "estado":
            print_status(args.repo)
        elif args.cmd == "descargar":
            download_segment(args.repo, args.sesion, args.segmento, args.repo_id, args.rama)
        elif args.cmd == "subir":
            plan = upload_plan(args.repo, args.sesion, args.segmento, args.revisor)
            for path, rel in plan:
                print(f"  {rel} ({human_size(path.stat().st_size)})")
            if not args.si:
                print("Simulacion: agrega --si para subir.")
            else:
                upload_segment(args.repo, args.sesion, args.segmento, args.revisor,
                               args.repo_id, args.rama, args.pr)
        elif args.cmd == "liberar":
            if not args.si:
                print("Agrega --si para confirmar el borrado de los MP4 locales.")
            else:
                free_segment(args.repo, args.sesion, args.segmento)
        return 0
    except EodavError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrumpido.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
