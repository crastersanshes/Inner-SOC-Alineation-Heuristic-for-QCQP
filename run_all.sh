#!/usr/bin/env bash
set -euo pipefail 

if ["$#" -ne 1]; then
	echo "Sin argumentos entregados... corriendo branch <MAIN>"
	echo "Para correr distintas branches usar"
	echo "$0 ./solver_app_<BRANCH>"
fi

SOLVER="$1"
INSTANCIAS="./Instancias"

if [! -x "$SOLVER"]; then 
	echo "Error: '$SOLVER' no existe o no es ejecutable"
	exit 1
fi

for lp_file in "$INSTANCIAS"/*.lp; do
	echo "====================================="
	echo "Corriendo $lp_file"
	echo "====================================="
	"$SOLVER" "lp_file"
done
