CXX = g++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra
SRC = src/model.cpp src/spec.cpp src/tree.cpp src/main.cpp
TEST_SRC = src/model.cpp src/spec.cpp src/tree.cpp tests/test_draft.cpp

draft: $(SRC) src/model.h src/spec.h src/tree.h
	$(CXX) $(CXXFLAGS) -o draft $(SRC)

test_draft: $(TEST_SRC) src/model.h src/spec.h src/tree.h
	$(CXX) $(CXXFLAGS) -o test_draft $(TEST_SRC)

test: draft test_draft
	./test_draft
	./draft verify

demo: draft
	./draft demo

bench: draft
	./draft bench

clean:
	rm -f draft test_draft

.PHONY: test demo bench clean
