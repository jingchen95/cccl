set -euo pipefail
cd "$1"
printf '%s  bundle.tar.gz\n' "$2" | sha256sum -c -
tar xzf bundle.tar.gz
python3 -B - "$3" <<'VERIFY'
from pathlib import Path
import hashlib,json,sys
b=Path('bundle')
assert hashlib.sha256((b/'manifest.json').read_bytes()).hexdigest()==sys.argv[1]
for n,d in json.loads((b/'manifest.json').read_text())['files'].items():
 assert hashlib.sha256((b/n).read_bytes()).hexdigest()==d,n
print('CPU analysis snapshot verified; no GPU executed')
VERIFY
python3 -B bundle/prepare_and_freeze.py
