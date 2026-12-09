# Plain clang++ builds (no Xcode). Metal shaders compile at runtime from engine/q4mob_kernels.metal.
CXX := xcrun clang++
FLAGS := -O3 -std=c++17 -fobjc-arc -Iengine
FW := -framework Foundation -framework Metal
ENGINE := engine/q4mob_engine.mm engine/q4mob_tokenizer.mm
HDRS := engine/q4mob_engine.h engine/memory_governor.h

all: out/spillway_cli out/replay out/probe_io out/cache_sim

out/spillway_cli: tools/spillway_cli.mm $(ENGINE) $(HDRS)
	@mkdir -p out && $(CXX) $(FLAGS) $(ENGINE) $< $(FW) -o $@
out/replay: stage0/probe/replay_main.mm $(ENGINE) $(HDRS)
	@mkdir -p out && $(CXX) $(FLAGS) $(ENGINE) $< $(FW) -o $@
out/probe_io: stage0/probe/probe_io.mm
	@mkdir -p out && $(CXX) -O3 -std=c++17 -fobjc-arc $< $(FW) -o $@
out/cache_sim: stage0/sim/cache_sim.cpp
	@mkdir -p out && clang++ -O3 -std=c++17 $< -o $@
.PHONY: all
