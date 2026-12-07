#!/usr/bin/env bash
#
# horn_poly_dumper.sh - generate a circular-horn TetGen project (horn.poly).
#
# Bash port of HornPolyDumper.m. The horn is a surface of revolution about z
# with the (z, radius) profile below; it is closed by a WavePort at z = 0,
# PerfectE walls along the throat and first flare section, and Radiation
# boundaries on the last two sections and on the aperture at z = 40 mm.
#
# The angular samples form a regular N-gon: the original MATLAB writes
#   X = cos(2*pi*linspace(0, N-1/N, N))
# which is the same as 2*pi*k/N modulo 2*pi.
#
# Usage: horn_poly_dumper.sh [output.poly] [-r]
#   output.poly  file to write (default: horn.poly)
#   -r           run ES on the generated project (10 GHz, p=1, fields+radiation)
#
# Set ES_BIN to the solver binary when using -r (default: ../bin/ES).

set -euo pipefail

out=horn.poly
run=0
for arg in "$@"; do
    case "$arg" in
        -r|--run) run=1 ;;
        -*) echo "unknown option: $arg" >&2; exit 2 ;;
        *) out=$arg ;;
    esac
done

awk '
BEGIN {
    PI = atan2(0, -1)
    N  = 51                     # angular samples per ring
    Nz = 5                      # rings along the axis
    z[1] = 0.000; z[2] = 0.010; z[3] = 0.030; z[4] = 0.030; z[5] = 0.040
    r[1] = 0.020; r[2] = 0.020; r[3] = 0.030; r[4] = 0.035; r[5] = 0.035

    # Nodes: ring j, sample k -> i = (j-1)*N + k + 1
    printf "#Nodes\n%d 3 0 0\n", Nz*N
    for (j = 1; j <= Nz; j++)
        for (k = 0; k < N; k++) {
            a = 2*PI*k/N
            printf "%d %e %e %e\n", (j-1)*N + k + 1, r[j]*cos(a), r[j]*sin(a), z[j]
        }

    printf "#Facets\n%d 1\n", N*(Nz-1) + 2

    # WavePort aperture at z = 0
    printf "1 0 2\n%d", N
    for (k = 1; k <= N; k++) printf " %d", k
    printf "\n"

    # PerfectE walls between rings i and i+1 (throat and first flare)
    for (i = 1; i <= Nz-3; i++)
        for (j = 1; j < N; j++)
            printf "1 0 1\n4 %d %d %d %d\n", (i-1)*N+j, i*N+j, i*N+j+1, (i-1)*N+j+1
    for (i = 1; i <= Nz-3; i++)
        printf "1 0 1\n4 %d %d %d %d\n", (i-1)*N+N, i*N+N, i*N+1, (i-1)*N+1

    # Radiation walls on the last two sections
    for (i = Nz-2; i <= Nz-1; i++)
        for (j = 1; j < N; j++)
            printf "1 0 3\n4 %d %d %d %d\n", (i-1)*N+j, i*N+j, i*N+j+1, (i-1)*N+j+1
    for (i = Nz-2; i <= Nz-1; i++)
        printf "1 0 3\n4 %d %d %d %d\n", (i-1)*N+N, i*N+N, i*N+1, (i-1)*N+1

    # Radiation aperture at the mouth
    printf "1 0 3\n%d", N
    for (k = 1; k <= N; k++) printf " %d", (Nz-1)*N + k
    printf "\n"

    printf "#Holes\n0\n"
    printf "#Regions\n1\n"
    printf "1 0 0 %g 0 %g\n", 0.5*(z[Nz]-z[1]), sqrt(r[1]*r[1])/10
    printf "#Solids 1\n"
    printf "WG1 1 1 0 0 vacuum\n"
    printf "#Boundaries 3\n"
    printf "PEC1 1 PerfectE\n"
    printf "WP1 2 WavePort 2\n"
    printf "RAD 3 Radiation\n"
}' > "$out"

echo "wrote $out"

if [ "$run" -eq 1 ]; then
    ES_BIN=${ES_BIN:-../bin/ES}
    "$ES_BIN" "$(basename "$out" .poly)" 10e9 +poly qa +p 1 +field +rad 51 101
fi
