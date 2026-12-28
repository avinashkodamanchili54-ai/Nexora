"""Joins the .partNN files back into whole models and checks every model against SHA256SUMS."""
import glob, hashlib, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
bad = 0
for line in open("SHA256SUMS", encoding="utf-8"):
    want, path = line.rstrip("\n").split("  ", 1)
    parts = sorted(glob.glob(glob.escape(path) + ".part[0-9][0-9]"))
    if parts and not os.path.exists(path):
        with open(path, "wb") as out:
            for part in parts:
                with open(part, "rb") as f:
                    while block := f.read(1 << 22):
                        out.write(block)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            digest.update(block)
    if digest.hexdigest() != want:
        bad += 1
        print("DAMAGED", path)
print("All models are complete." if not bad else f"{bad} damaged")
