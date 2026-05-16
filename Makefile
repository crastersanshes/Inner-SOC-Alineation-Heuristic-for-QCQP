# --------------------------------------
# Makefile CachyOS (puki edition)
# --------------------------------------

# Conf. compilador
CXX = g++
CXXFLAGS = -m64 -g -O3 -std=c++17 -Wall -Wextra

# Ruta grb - ACTUALIZADA A 13.0.1
GUROBI_DIR = /opt/gurobi1301/linux64
# Ruta de tu proyecto actual (ajustada a tu nuevo usuario)
VER_DIR = /home/craster/Proyectos/NonLinearOPT/Programs/InnerModelHeuristic/

# Rutas para includes (Agregamos Eigen3 aquí)
INCLUDES = -I. \
           -I$(GUROBI_DIR)/include \
           -I/usr/include/eigen3 \
           -I$(VER_DIR)/

# Rutas para linker y RPATH (para que encuentre las .so sin problemas)
LDFLAGS  = -L$(GUROBI_DIR)/lib -Wl,-rpath,$(GUROBI_DIR)/lib

# Binarios de Gurobi (Actualizado a gurobi131)
LDLIBS   = -lgurobi_c++ -lgurobi130 -lm

# Branch actual (/ → _ para nombres de archivo)
BRANCH   := $(shell git rev-parse --abbrev-ref HEAD | tr '/' '_')

# Ejecutable
TARGET   = solver_app_$(BRANCH)


# SRCS
SRCS     = main.cpp inner_approx.cpp log.cpp #en cada llamada del makefile se compilan ambos scripts

# ===========================================
# Reglas de compilación
# ===========================================
all: $(TARGET)

$(TARGET): $(SRCS) git_branch.h
	@echo "--- Compilando y Enlazando ---"
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(SRCS) -o $(TARGET) $(LDFLAGS) $(LDLIBS)
	@echo "--- ¡Éxito! Ejecuta con ./$(TARGET) <ruta/instancia> ---"

git_branch.h:
	echo "#define GIT_BRANCH \"$(BRANCH)\"" > git_branch.h

clean:
	@echo "--- Limpiando archivos ---"
	rm -f $(TARGET)

.PHONY: all clean git_branch.h
