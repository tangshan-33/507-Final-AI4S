"""Restore the bundled experiment results using only the Python standard library."""
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]

def main():
    restored = 0
    with ZipFile(ROOT / "results.zip") as archive:
        for member in archive.infolist():
            relative = Path(member.filename)
            if (relative.is_absolute() or ".." in relative.parts
                    or not relative.parts or relative.parts[0] != "results"):
                raise ValueError(f"Unexpected archive path: {member.filename}")
            target = (ROOT / relative).resolve()
            if not target.is_relative_to(ROOT / "results"):
                raise ValueError(f"Archive path escapes results directory: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(member))
                restored += 1
    print(f"Results ready: restored {restored} missing files; existing results preserved.")

if __name__ == "__main__":
    main()
