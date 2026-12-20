#!/usr/bin/env bash
# kana — every gate: the reference, the suites on three targets, the bundle as a consumer takes it, the examples, the fuzzer,
# hygiene and the ledger, and last, alone, the benches. CI runs this script whole.
#
#   bash scripts/gates.sh            # logs in build/gates/
#
# - A lane is a list of steps that run one after another in a copy of the tree of its own, build/gates/<lane>/: `cyrius`
#   writes lib/ and build/, so two of its commands must not share a tree. Lanes do not depend on each other and run
#   together, KANA_JOBS at once (half the processors, at most 8).
# - Everything under wine is in one lane: `cyrius test --win` runs that overlap have hung and died.
# - The benches run when every lane is done, so that nothing is beside them. Their times are not gated.
# - The gate verifies and never repairs, and nothing is staged. No Rust is compiled or run.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 2
OUT=$ROOT/build/gates
rm -rf "$OUT" && mkdir -p "$OUT"
export WINEDEBUG=-all
for v in $(compgen -e); do case $v in CYRIUS_HOME) ;; CYRIUS_*) unset "$v" ;; esac; done
ulimit -c 0                                     # a crash under qemu would leave a large core
PY="python3 -I -B"
CORES=$(nproc)
JOBS=${KANA_JOBS:-$((CORES / 2 > 8 ? 8 : CORES / 2 > 1 ? CORES / 2 : 1))}
for tool in qemu-aarch64 wine rsync; do
    command -v "$tool" > /dev/null || { echo "gates.sh: $tool is required"; exit 2; }
done
T0=$(date +%s)
SUITES=$(find tests -name '*.tcyr' | wc -l)

# hisab 3.5.0's own warnings under this toolchain, in code the bridge does not reach (docs/development/dependency-watch.md).
# They are hisab's to clear, and its tree in work has; until the pin moves they are not kana's. Any other warning fails.
HISAB_OWN='^warning:lib/hisab\.cyr:'
step() { # step <name> <pattern its log must have> <cmd...> : one line for the step, and its log's end when it fails
    local name=$1 pat=$2 log rc t
    shift 2
    log=$OUT/$LANE.$name.log
    t=$(date +%s)
    "$@" > "$log" 2>&1
    rc=$?
    if [ $rc -eq 0 ] && tr -d '\r' < "$log" | grep -qE "$pat" && ! grep -vE "$HISAB_OWN" "$log" | grep -qiE '^warning|: warning|Traceback'; then
        echo "ok    $LANE $name ($(($(date +%s) - t)) s)"
    else
        echo "FAIL  $LANE $name (exit $rc)"
        grep -vE "^note|^ *note|$HISAB_OWN" "$log" | tail -15 | sed 's/^/      | /'
    fi
}
tests() { # tests <name> <flags...> : the whole suite, every one of which must have a clean summary of its own
    local name=$1 n
    shift
    step "$name" "^$SUITES passed, 0 failed" cyrius test "$@"
    n=$(tr -d '\r' < "$OUT/$LANE.$name.log" | grep -cE '^[1-9][0-9]* passed, 0 failed \([1-9][0-9]* total\)$')
    [ "$n" -eq "$SUITES" ] || echo "FAIL  $LANE $name ($n of $SUITES suites have a clean summary)"
}
programs() { # programs <how to run one> <flags...> : the examples, and the bundle included alone
    local how=$1 e
    shift
    for e in docs/examples/*.expected; do
        e=$(basename "$e" .expected)
        step "example-$e-build" 'OK \(' cyrius build "$@" "docs/examples/$e.cyr" "build/$e"
        step "example-$e" '^as expected$' bash -c "$how build/$e | tr -d '\r' | diff - docs/examples/$e.expected && echo as expected"
    done
    printf 'include "dist/kana.cyr"\n\nalloc_init();\nprintln("kana bundle ready");\nsys_exit_group(0);\n' > build/consumer.cyr
    for d in "" "-D KANA_LOGGING"; do
        # shellcheck disable=SC2086
        step "consumer${d:+-logging}-build" 'OK \(' cyrius build "$@" $d build/consumer.cyr build/consumer
        step "consumer${d:+-logging}" '^kana bundle ready' bash -c "$how build/consumer"
    done
}
lane() { # lane <name> <function> : in a copy of the tree, when there is room for it
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
    (
        LANE=$1
        mkdir -p "$OUT/$1/build"
        rsync -a --exclude /build --exclude /rust-old --exclude /.git "$ROOT/" "$OUT/$1/"
        cd "$OUT/$1" && $2
    ) > "$OUT/$1.lane" 2>&1 &
}

reference() {
    step mp 'self-checks pass' $PY scripts/oracle/mp.py
    step examples ' 0 not current' $PY scripts/oracle/examples.py --check .
    step ledger ' 0 problems' $PY scripts/test_ledger.py .
}
elf() { tests suites; step main '^kana ready' bash -c 'cyrius build && ./build/kana'; programs env; }
bounds() { tests suites --bounds; }
logging() { tests suites -D KANA_LOGGING; }
aarch64() { tests suites --aarch64; programs qemu-aarch64 --aarch64; }
pe() { tests suites --win; programs wine --win; }
fuzz() { step json '^=== 1 passed, 0 failed ===' cyrius fuzz --poison=ab --bounds; }
coverage() { step functions 'Functions executed' cyrius coverage --exec --min 90; }
hygiene() {
    local f out
    step bundles ' current: ' cyrius distlib --check
    step vet '' cyrius vet src/main.cyr
    for f in $(find src tests scripts/probes docs/examples -name '*.*cyr' | LC_ALL=C sort); do
        cyrius fmt --check "$f" > /dev/null 2>&1 || echo "FAIL  $LANE fmt $f"
        out=$(cyrius lint "$f" 2>&1) # it exits 0 with warnings
        if echo "$out" | grep -qE '^ +warn |: warning|^error'; then echo "FAIL  $LANE lint $f"; echo "$out" | grep -E '^ +warn' | head -3; fi
        cyrius doc --check "$f" > /dev/null 2>&1 || echo "FAIL  $LANE doc $f"
    done
    echo "ok    $LANE fmt, lint and doc of every file, unless said"
}

LANE=reference
{
    # Alone, before the lanes: they share ~/.cyrius/deps, and each lane's resolve clones a dependency that is not there. On a cold
    # cache, as CI's is, two clones of hisab ran at once and the second refused the first's half-made checkout as tampered. This
    # fills the cache, writes nothing in the tree, and fails when lib/ or cyrius.lock is not what the tags give.
    step lock '' cyrius deps --locked
    if [ -f tests/golden/truth.tsv ]; then
        step corpus 'rows, the recorded digest' $PY scripts/oracle/gen.py --digest .
    else # alone: it takes every processor it is given, and the suites need what it writes
        step corpus 'rows, the recorded digest' env KANA_WORKERS="$CORES" $PY scripts/oracle/gen.py --corpus .
    fi
} | tee "$OUT/corpus.lane"
for l in reference elf bounds logging aarch64 pe fuzz coverage hygiene; do lane $l $l; done
wait
cat "$OUT"/[!c]*.lane "$OUT"/coverage.lane

digests=$(for l in elf bounds logging aarch64 pe; do tr -d '\r' < "$OUT/$l.suites.log" | grep '^digest '; done | sort | uniq -c)
if [ "$(echo "$digests" | wc -l)" -eq 1 ] && echo "$digests" | grep -q '^ *5 digest'; then
    echo "ok    the same bits on every target:$digests"
else
    echo "FAIL  the targets' bits differ: $digests" | tee "$OUT/digest.lane"
fi
LANE=benches
step run '^=== [1-9][0-9]* passed, 0 failed ===' cyrius bench | tee "$OUT/benches.lane"

bad=$(cat "$OUT"/*.lane | grep -c '^FAIL')
echo "=== $(cat "$OUT"/*.lane | grep -c '^ok') steps passed, $bad failures, $(($(date +%s) - T0)) s"
[ "$bad" -eq 0 ]
