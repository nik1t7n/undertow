# Plain clang++ builds (no Xcode). Metal shaders compile at runtime from engine/q4mob_kernels.metal.
CXX := xcrun clang++
FLAGS := -O3 -std=c++17 -fobjc-arc -Iengine
FW := -framework Foundation -framework Metal
ENGINE := engine/q4mob_engine.mm engine/q4mob_tokenizer.mm
HDRS := engine/q4mob_engine.h engine/memory_governor.h

all: out/undertow_cli out/undertow_serve out/undertow_dit out/undertow_loop out/undertow_omni out/replay out/probe_io out/cache_sim out/undertow_eval

out/undertow_cli: tools/undertow_cli.mm $(ENGINE) $(HDRS)
	@mkdir -p out && $(CXX) $(FLAGS) $(ENGINE) $< $(FW) -o $@
out/undertow_eval: tools/undertow_eval.mm $(ENGINE) $(HDRS)
	@mkdir -p out && $(CXX) $(FLAGS) $(ENGINE) $< $(FW) -o $@
out/undertow_serve: tools/undertow_serve.mm tools/serve/json.h tools/serve/json_grammar.h tools/serve/qwen_protocol.h $(ENGINE) $(HDRS)
	@mkdir -p out && $(CXX) $(subst c++17,c++20,$(FLAGS)) -Itools $(ENGINE) $< $(FW) -o $@
out/undertow_dit: tools/undertow_dit.mm engine/udit_engine.mm engine/udit_engine.h
	@mkdir -p out && $(CXX) $(FLAGS) engine/udit_engine.mm $< $(FW) -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph -framework ImageIO -framework CoreGraphics -framework UniformTypeIdentifiers -o $@
out/undertow_loop: tools/undertow_loop.mm engine/uloop_engine.mm engine/uloop_engine.h
	@mkdir -p out && $(CXX) $(FLAGS) engine/uloop_engine.mm $< $(FW) -o $@
out/undertow_omni: tools/undertow_omni.mm engine/uomni_engine.mm engine/uomni_engine.h engine/q4mob_tokenizer.mm engine/q4mob_tokenizer.h
	@mkdir -p out && $(CXX) $(FLAGS) engine/uomni_engine.mm engine/q4mob_tokenizer.mm $< $(FW) -framework MetalPerformanceShaders -framework Accelerate -framework AVFoundation -o $@
out/replay: stage0/probe/replay_main.mm $(ENGINE) $(HDRS)
	@mkdir -p out && $(CXX) $(FLAGS) $(ENGINE) $< $(FW) -o $@
out/probe_io: stage0/probe/probe_io.mm
	@mkdir -p out && $(CXX) -O3 -std=c++17 -fobjc-arc $< $(FW) -o $@
out/cache_sim: stage0/sim/cache_sim.cpp
	@mkdir -p out && clang++ -O3 -std=c++17 $< -o $@
.PHONY: all
