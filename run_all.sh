#!/usr/bin/env bash
set -euo pipefail 

if [ "$#" -ne 1 ]; then
	echo "Uso: $0 <ruta_SOLVER>"
	echo "Ejemplo: $0 ./solver_main"
	exit 1
fi

SOLVER="$1"
INSTANCIAS="./Instancias"
IGNORAR=(
	"ngone.lp"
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
	"$SOLVER" "$lp_file"
done
