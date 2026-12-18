"""Read ELF evidence without invoking the candidate or its dynamic loader."""
import hashlib
import os
from pathlib import Path
import re
import stat
import subprocess

from strata_control import sysinfo


class Refused(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__("; ".join(f"{r['code']}: {r['message']}" for r in report["reasons"]))


def stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def identity(path, *, cached=None):
    path = Path(path).resolve(strict=True)
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"expected regular file: {path}")
    if cached and cached.get("stamp") == list(stamp(before)):
        digest = cached["sha256"]
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError(f"invalid cached hash: {path}")
    else:
        with path.open("rb") as stream:
            if stamp(os.fstat(stream.fileno())) != stamp(before):
                raise ValueError(f"file changed before hashing: {path}")
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if stamp(before) != stamp(path.stat()):
        raise ValueError(f"file changed while hashing: {path}")
    return {"path": str(path), "sha256": digest, "stamp": list(stamp(before))}


def read_dynamic(executable):
    path = Path(executable).resolve(strict=True)
    result = subprocess.run(["readelf", "-hdnW", "--", str(path)], check=False,
                            capture_output=True, text=True, errors="replace", timeout=30,
                            env={"PATH": os.defpath, "LC_ALL": "C"})
    def header(field):
        match = re.search(rf"^\s*{field}:\s*(.+)$", result.stdout, re.M)
        return match[1] if match else None

    tags = {}
    for key, value in re.findall(r"\((NEEDED|RUNPATH|RPATH|SONAME)\).*?\[([^\]]*)\]", result.stdout):
        tags.setdefault(key, []).append(value)
    return {"needed": tags.get("NEEDED", []), "runpath": ":".join(tags["RUNPATH"]).split(":") if "RUNPATH" in tags else [],
            "rpath": ":".join(tags["RPATH"]).split(":") if "RPATH" in tags else [],
            "soname": next(iter(tags.get("SONAME", [])), None), "machine": header("Machine"),
            "elf_type": header("Type"), "elf_class": header("Class"), "build_id": header("Build ID"),
            "readelf_exit": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def finding(code, message):
    return {"code": code, "message": message}


def library_matches(name, soname):
    family = soname.split(".so", 1)[0] + ".so"
    return name == family or name.startswith(family + ".")


def check_sonames(names, policy, *, loaded=False):
    findings = []
    required = policy["required_sonames"]
    for role, expected in (required | policy.get("optional_sonames", {})).items():
        found = [name for name in names if library_matches(name, expected)]
        conflict = policy.get("reject_conflicting_majors", True) and any(name != expected for name in found)
        if conflict or role in required and expected not in found:
            code = "CUDA_RUNTIME_MISMATCH" if role == "cudart" else "BLAS_LIBRARY_MISMATCH"
            if loaded and not found:
                code = "LOADED_LIBRARY_MISSING"
            findings.append(finding(code, f"{role} requires {expected}, observed {found}"))
    return findings


def expand_directory(value, origin):
    expanded = value.replace("${ORIGIN}", str(origin)).replace("$ORIGIN", str(origin))
    if not expanded.startswith("/") or "$" in expanded:
        return None
    return Path(expanded).resolve()


def check_linkage(executable, policy=None, *, toolkit_root=None, env=None, reader=read_dynamic, prepared=None):
    env = os.environ if env is None else env
    report = {"executable": None, "elf": None, "expected_libraries": [], "reasons": []}
    reasons = report["reasons"]
    try:
        binary = report["executable"] = identity(executable, cached=(prepared or {}).get("executable"))
        path = Path(binary["path"])
        elf = report["elf"] = reader(path)
        if list(stamp(path.stat())) != binary["stamp"]:
            raise ValueError("executable changed during ELF inspection")
        machine = {"x86_64": "Advanced Micro Devices X86-64", "aarch64": "AArch64"}.get(sysinfo.machine())
        expected_machine = (policy or {}).get("elf_machine", machine)
        if (elf["readelf_exit"] or not elf["machine"] or not elf["elf_type"]
                or elf["elf_type"].split()[0] not in ("DYN", "EXEC")
                or expected_machine and elf["machine"] != expected_machine):
            reasons.append(finding("ELF_INVALID", f"ELF executable architecture or metadata mismatch: {path}"))
        if policy is not None:
            if policy.get("schema_version") != 1 or not policy.get("required_sonames"):
                raise ValueError("invalid or unversioned build policy")
            reasons.extend(check_sonames(elf["needed"], policy))
            if policy.get("require_runpath") and not elf["runpath"]:
                reasons.append(finding("RUNPATH_MISSING", "policy requires DT_RUNPATH"))
            root = Path(toolkit_root).resolve() if toolkit_root else None
            if (not root and any("${toolkit_root}" in p for p in policy["allowed_library_directories"])):
                reasons.append(finding("TOOLKIT_ROOT_MISSING", "select an approved toolkit root"))
            allowed = [directory for value in policy["allowed_library_directories"]
                       if (root or "${toolkit_root}" not in value)
                       and (directory := expand_directory(value.replace("${toolkit_root}", str(root)), path.parent))]
            overrides = re.split("[:;]", env["LD_LIBRARY_PATH"]) if env.get("LD_LIBRARY_PATH") else []
            embedded = elf["runpath"] or elf["rpath"]
            search = [expand_directory(entry, path.parent) for entry in overrides + embedded]
            if (any(p not in allowed for p in search) or embedded and not any(p in allowed for p in search)
                    or any(env.get(k) for k in ("LD_PRELOAD", "LD_AUDIT"))):
                reasons.append(finding("LIBRARY_SEARCH_UNAPPROVED", "effective ELF search includes an unapproved entry"))
            for role, soname in (policy["required_sonames"] | policy.get("optional_sonames", {})).items():
                directory = next((p for p in search if p in allowed and (p / soname).is_file()), None)
                if directory is None:
                    if role in policy["required_sonames"] and not reasons:
                        reasons.append(finding("LIBRARY_UNRESOLVED", f"{soname} absent from approved search"))
                    continue
                prior = next((item for item in (prepared or {}).get("expected_libraries", [])
                              if item["role"] == role and item["resolved_path"] == str((directory / soname).resolve())), None)
                library = library_identity(role, directory / soname, "static", reader, cached=prior)
                if Path(library["resolved_path"]).parent not in allowed:
                    reasons.append(finding("LIBRARY_SEARCH_UNAPPROVED", f"{soname} resolves outside the approved directories"))
                if library["soname"] != soname:
                    reasons.append(finding("LIBRARY_SONAME_MISMATCH", f"{directory / soname} reports {library['soname']}"))
                report["expected_libraries"].append(library)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        reasons.append(finding("BUILD_UNVERIFIED", str(error)))
    report["status"] = "refused" if reasons else "accepted" if policy else "observed"
    return report


def library_identity(role, path, observation, reader=read_dynamic, cached=None):
    file = identity(path, cached=cached)
    elf = reader(file["path"])
    if elf["readelf_exit"] or not elf["soname"] or list(stamp(Path(file["path"]).stat())) != file["stamp"]:
        raise ValueError(f"library identity unverified: {path}")
    return {"role": role, "soname": elf["soname"], "resolved_path": file["path"],
            "sha256": file["sha256"], "build_id": elf["build_id"],
            "version": Path(file["path"]).name.partition(".so.")[2] or elf["soname"].partition(".so.")[2] or None, "observation": observation,
            "stamp": file["stamp"]}


def loaded_libraries(pid, binary, policy, *, proc=Path("/proc"), reader=read_dynamic, expected=(), previous=(), process_start_id=None):
    process = proc / str(pid)
    def verify_start():
        if process_start_id is not None:
            current = (process / "stat").read_text().rsplit(")", 1)[1].split()[19]
            if process_start_id != current:
                raise ValueError("PID was reused after starting the measured executable")

    verify_start()
    if list(stamp((process / "exe").stat())) != binary["stamp"]:
        raise ValueError("actual process executable differs from preflight")
    if policy is None:
        return []
    roles = policy["required_sonames"] | policy.get("optional_sonames", {}) | {"cuda_driver": "libcuda.so.1"}
    libraries = {}
    for line in (process / "maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[-1].startswith("/"):
            continue
        path = Path(fields[-1].removesuffix(" (deleted)"))
        role = next((key for key, soname in roles.items() if library_matches(path.name, soname)), None)
        if role is None or path in libraries:
            continue
        if fields[-1].endswith(" (deleted)"):
            raise ValueError(f"mapped library was deleted: {path}")
        info = path.stat()
        if ([os.major(info.st_dev), os.minor(info.st_dev)] != [int(n, 16) for n in fields[3].split(":")]
                or info.st_ino != int(fields[4])):
            raise ValueError(f"mapped library identity changed: {path}")
        cached = next((item for item in [*previous, *expected]
                       if item["stamp"] == list(stamp(info))), None)
        if cached:
            libraries[path] = {**cached, "observation": "process_maps"}
        else:
            libraries[path] = library_identity(role, path, "process_maps", reader)
    if list(stamp((process / "exe").stat())) != binary["stamp"]:
        raise ValueError("process identity changed while reading maps")
    verify_start()
    return list(libraries.values())


def check_loaded_libraries(libraries, policy, expected):
    reasons = check_sonames([lib["soname"] for lib in libraries], policy, loaded=True)
    for lib in libraries:
        approved = [item for item in expected if item["role"] == lib["role"]]
        if approved and not any(all(lib[key] == item[key] for key in ("sha256", "resolved_path")) for item in approved):
            reasons.append(finding("LOADED_LIBRARY_MISMATCH", f"unapproved mapped library: {lib['resolved_path']}"))
    return reasons


def runtime_devices(engine, argv):
    devices = []
    order = []
    if "--gpus" in argv:
        order = [int(i) for i in argv[argv.index("--gpus") + 1].split(",")]
    for key, value in engine.items():
        match = re.fullmatch(r"device_pci_(\d+)", key)
        if match:
            index = int(match[1])
            stage_key = engine.get(f"device_stage_{index}")
            stage = int(stage_key) if stage_key is not None else order.index(index) if index in order else None
            devices.append({"engine_index": index, "pci_bus_id": value, "stage": stage,
                            "role": ("main" if stage == 0 else "helper") if stage is not None else "visible"})
    return sorted(devices, key=lambda row: row["engine_index"])
