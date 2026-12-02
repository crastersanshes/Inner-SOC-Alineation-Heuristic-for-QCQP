# Thanks to Job Vranish (https://spin.atomicobject.com/2016/08/26/makefile-c-projects/)
TARGET_EXEC := qcqp-soc

BUILD_DIR := ./build
SRC_DIRS := ./src

# --- Toolkit de C++ ---
GUROBI_HOME := /opt/gurobi1301/linux64
GUROBI_INC := $(GUROBI_HOME)/include
EIGEN_INC := /usr/include/eigen3
GUROBI_LIB := $(GUROBI_HOME)/lib

# find all the cpp files
SRCS := $(shell find $(SRC_DIRS) -name '*.cpp')

# Prepends BUILD_DIR and appends .o to every src file
# As an example, ./your_dir/hello.c turns into ./build/./your_dir/hello.c.o
OBJS := $(SRCS:%=$(BUILD_DIR)/%.o)

# str substitution
# As an example, ./build/hello.c.o turns into ./build/hello.c.d
DEPS := $(OBJS:.o=.d)

# Every folder in ./src will need to be passed to GCC so that it can find header files
INC_DIRS := $(shell find $(SRC_DIRS) -type d)

# Add a prefix to INC_DIRS. So moduleA would become -ImoduleA. GCC understands this -I flag
# Sumamos el include de MOSEK (mosek.h) al final.
INC_FLAGS := $(addprefix -I,$(INC_DIRS)) -isystem$(GUROBI_INC) -isystem$(EIGEN_INC)

# The -MMD and -MP flags together generate Makefiles for us!
# These files will have .d instead of .o as the output.
CXX := g++

CPPFLAGS := $(INC_FLAGS) -MMD -MP

CXXFLAGS := -std=c++20 -O3 -g -Wall -Wextra

LDFLAGS := -L$(GUROBI_LIB) -Wl,-rpath,$(GUROBI_LIB) 
LDLIBS := -lgurobi_c++ -lgurobi130 -lm

# Reglas de compilación
$(BUILD_DIR)/$(TARGET_EXEC): $(OBJS)
	$(CXX) $(OBJS) -o $@ $(LDFLAGS) $(LDLIBS)
	@echo "Build successful: $@"

$(BUILD_DIR)/%.cpp.o: %.cpp
	mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

.PHONY: clean
clean:
	rm -rf $(BUILD_DIR)

# Include the .d makefiles. The - at the front suppresses the errors of missing
# Makefiles. Initially, all the .d files will be missing, and we don't want those
# errors to show up.
-include $(DEPS)
