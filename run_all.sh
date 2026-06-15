#!/usr/bin/env bash
  set -euo pipefail

  if [ "$#" -lt 1 ]; then
      echo "Uso: $0 <ruta_SOLVER> [flags opcionales]"
      echo "Ejemplo: $0 ./solver_main --max-iter 100 --solution-limit 3"
      exit 1
  fi

  SOLVER="$1"
  EXTRA_ARGS=("${@:2}")
  INSTANCIAS="./Instancias"
  IGNORAR=(
      "ngone.lp"
      "camshape100.lp"
      "camshape200.lp"
      "camshape400.lp"
      "camshape800.lp"
      "dispatch.lp"
  )

  if [ ! -x "$SOLVER" ]; then
      echo "Error: '$SOLVER' no existe o no es ejecutable"
      exit 1
  fi

  if [[ "$SOLVER" != */* ]]; then
      SOLVER="./$SOLVER"
  fi

  for lp_file in "$INSTANCIAS"/*.lp; do
      nombre=$(basename "$lp_file")
      if [[ " ${IGNORAR[*]} " == *" $nombre "* ]]; then
          echo "Ignorando $nombre"
          continue
      fi

      echo "====================================="
      echo "Corriendo $lp_file"
      echo "====================================="
      "$SOLVER" "$lp_file" "${EXTRA_ARGS[@]}"
  done
