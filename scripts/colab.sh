#!/usr/bin/env bash
# Colab CLI で、ローカルの特定コミットを実行する。
#   colab.sh pack                  HEAD を COMMIT 付きの tar.gz にする
#   colab.sh deploy                転送・展開（outputs/ は残る）
#   colab.sh start NAME CMD...     VM 上で切り離して実行（ログ: outputs/logs/NAME.log）
#   colab.sh status NAME           ログの末尾と終了コード
#   colab.sh fetch PATH...         VM の PATH を取得して展開（PNG は各実行の最後の 1 枚のみ）
set -euo pipefail
cd "$(dirname "$0")/.."
S="${COLAB_SESSION:-eoc}"
R=/content/edge_of_chaos
T=outputs/transfer
mkdir -p "$T"
py() { colab exec -s "$S" --timeout 600; }

pack() {
  [ -z "$(git status --porcelain)" ] || { echo "未コミットの変更があります" >&2; exit 1; }
  git rev-parse HEAD > "$T/COMMIT"
  git archive --format=tar.gz --prefix=edge_of_chaos/ --add-file="$T/COMMIT" -o "$T/code.tar.gz" HEAD
  echo "$T/code.tar.gz ($(cat "$T/COMMIT"))"
}

cmd="$1"; shift
case "$cmd" in
  pack) pack ;;
  deploy)
    pack
    colab upload -s "$S" "$T/code.tar.gz" /content/code.tar.gz
    py <<P
import subprocess, pathlib, shutil
r = pathlib.Path("$R")
for d in ("src", "scripts", "tests"): shutil.rmtree(r / d, ignore_errors=True)
subprocess.run(["tar", "xzf", "/content/code.tar.gz", "-C", "/content"], check=True)
print("deployed", (r / "COMMIT").read_text().strip())
P
    ;;
  start)
    name="$1"; shift
    line=$(printf '%q ' "$@")
    b64=$(printf '%s' "$line" | base64 -w0)
    py <<P
import base64, subprocess, pathlib
d = pathlib.Path("$R/outputs/logs"); d.mkdir(parents=True, exist_ok=True)
(d / "$name.exit").unlink(missing_ok=True)
line = base64.b64decode("$b64").decode()
subprocess.Popen(["bash", "-c", f"{line} > {d}/$name.log 2>&1; echo \$? > {d}/$name.exit"],
                 cwd="$R", start_new_session=True)
print("started:", line)
P
    ;;
  status)
    py <<P
import pathlib
d = pathlib.Path("$R/outputs/logs")
print("\n".join((d / "$1.log").read_text(errors="replace").splitlines()[-25:]))
e = d / "$1.exit"
print("EXIT", e.read_text().strip() if e.exists() else "(running)")
P
    ;;
  fetch)
    list=$(printf '"%s",' "$@")
    py <<P
import pathlib, tarfile
r = pathlib.Path("$R")
with tarfile.open("/content/fetch.tar.gz", "w:gz") as tar:
    for p in [$list]:
        root = r / p
        for f in ([root] if root.is_file() else sorted(root.rglob("*"))):
            if not f.is_file() or f.name.startswith("checkpoint.tmp"): continue
            if f.parent.name == "frames" and f != max(f.parent.glob("*.png")): continue
            tar.add(f, f.relative_to(r))
P
    colab download -s "$S" /content/fetch.tar.gz "$T/fetch.tar.gz"
    tar xzf "$T/fetch.tar.gz"
    echo "fetched: $*"
    ;;
  *) echo "unknown: $cmd" >&2; exit 2 ;;
esac
