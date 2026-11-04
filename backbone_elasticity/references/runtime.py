import argparse
import json
import os
from pathlib import Path
import subprocess
from .paths import cache_directory


def source_directory():
    return Path(os.environ.get("BACKBONE_ELASTICITY_BACKBONEDBN_SOURCE",
                               cache_directory() / "backboneDBN-0.24")).expanduser()


def fb5_build_command(binary, *, upstream_build=None, upstream_source=None,
                      compiler="g++", extra_flags=()):
    source = Path(upstream_source or upstream_build or source_directory()).absolute()
    build = Path(upstream_build or source).absolute()
    return [str(build / "libtool"), "--tag=CXX", "--mode=link", compiler,
            "-O2", "-std=gnu++11", *map(str, extra_flags),
            "-I" + str(source / "src"), "-I" + str(build),
            str(Path(__file__).with_name("fb5_native.cpp").absolute()),
            str(build / "src/libDBN.la"), "-o", str(Path(binary).absolute())]


def torus_build_command(upstream_source, upstream_build, output, *, compiler="g++"):
    source, build = Path(upstream_source).absolute(), Path(upstream_build).absolute()
    return [compiler, "-O2", "-std=gnu++11", "-I" + str(source / "src"),
            "-I" + str(build), str(Path(__file__).with_name("torus_native.cpp").absolute()),
            str(build / "src/.libs/libDBN.a"), "-lgfortran", "-o", str(Path(output).absolute())]


def build_plan(source, build, output, *, jobs=1, compiler="g++", fortran="gfortran",
               configure_args=()):
    """Return (argv, cwd) pairs without running a compiler or creating directories."""
    if isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    source, build, output = (Path(x).absolute() for x in (source, build, output))
    return [(["sh", str(source / "configure"), "--disable-python-interface",
              "CXX=" + compiler, "F77=" + fortran, "FC=" + fortran,
              "CXXFLAGS=-O2 -std=gnu++11", *map(str, configure_args)], build),
            (["make", "-C", "src", "-j" + str(jobs)], build),
            (fb5_build_command(output / "fb5_native", upstream_source=source,
                               upstream_build=build, compiler=compiler), build),
            (torus_build_command(source, build, output / "torus_native", compiler=compiler), build)]


def build_native(source, build, output, *, jobs=1, compiler="g++", fortran="gfortran",
                 configure_args=()):
    """Explicit execution; callers choose permitted compute resources. No scheduler calls."""
    source, build, output = (Path(x).absolute() for x in (source, build, output))
    if os.name == "nt":
        raise RuntimeError("Use Linux or WSL for the POSIX BackboneDBN C++ runtime")
    if not (source / "configure").is_file():
        raise FileNotFoundError("Acquire BackboneDBN 0.24 using backbone-elasticity download-references")
    plan = build_plan(source, build, output, jobs=jobs, compiler=compiler,
                      fortran=fortran, configure_args=configure_args)
    build.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=True)
    for binary in (output / "fb5_native", output / "torus_native"):
        if binary.exists():
            raise FileExistsError(binary)
    environment = dict(os.environ)
    completed = []
    with (build / "build.log").open("x", encoding="utf-8") as log:
        for command, cwd in plan:
            log.write(json.dumps(command) + "\n")
            log.flush()
            process = subprocess.run(command, cwd=cwd, env=environment,
                                     stdout=log, stderr=subprocess.STDOUT, check=False)
            completed.append({"argv": command, "returncode": process.returncode})
            (build / "commands.json").write_text(json.dumps(completed, indent=2) + "\n",
                                                  encoding="utf-8")
            if process.returncode:
                raise RuntimeError(f"Native build failed; inspect {build / 'build.log'}")
    return {"fb5": output / "fb5_native", "torus": output / "torus_native"}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="backbone-elasticity build-references",
        description="Build native reference-model samplers.")
    parser.add_argument("--source", type=Path, default=source_directory())
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--compiler", default="g++")
    parser.add_argument("--fortran", default="gfortran")
    parser.add_argument("--configure-arg", action="append", default=[])
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    keywords = dict(jobs=args.jobs, compiler=args.compiler, fortran=args.fortran,
                    configure_args=args.configure_arg)
    if args.plan_only:
        print(json.dumps([{"argv": cmd, "cwd": str(cwd)} for cmd, cwd in
                          build_plan(args.source, args.build, args.output, **keywords)], indent=2))
    else:
        print(json.dumps({k: str(v) for k, v in
                          build_native(args.source, args.build, args.output, **keywords).items()}, indent=2))


if __name__ == "__main__":
    main()
