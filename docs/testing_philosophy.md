# testing philosophy & strategy

tests are not a chore; they are a development tool for enabling speed and confidence. a good test suite allows for aggressive refactoring and experimentation without fear of introducing silent, catastrophic bugs.

we do not chase coverage metrics. we write tests that provide the most value, organized in a way that maximizes clarity and developer velocity.

---

### the guiding principle: organize by feature, execute by marker

the structure of our test suite mirrors the structure of our `src` code. tests for a feature live in a single file named after that feature (e.g., tests for `src/directmultistep/data/tokenizer.py` live in `tests/test_data_processing.py`).

we **do not** separate tests into `unit/` and `integration/` folders. this is a brittle, ambiguous pattern. instead, we use `pytest` markers to tag tests by their *type* and *speed*. this decouples the logical organization of our code from our test execution strategy.

**why this is superior:**
1.  **colocation:** a fast shape-checking test for a model lives right next to a slow numerical regression test for the same model. they are testing the same component, so they belong in the same file.
2.  **no ambiguity:** a test is tagged with its properties. there is no debate about which folder it "belongs" in.
3.  **flexible execution:** we can run any combination of tests from the command line (e.g., "run all fast tests," "run only regression tests," "run all tests for the data module") without changing the file structure.

---

### the testing pyramid & our markers

we use three primary markers to classify our tests. every test function should fall into one of these categories.

#### Level 1: `@pytest.mark.unit` (the foundation)
-   **purpose:** to verify a single, isolated function or method. the business logic of our code.
-   **what:** tokenizers, metric calculations, pure utility functions, serialization methods on data classes.
-   **rules:**
    -   **must** be fast (milliseconds).
    -   **must** be deterministic.
    -   **must not** have any external dependencies (no network, no disk i/o, no `nn.Module` instantiation).
-   **default execution:** run constantly during local development.

#### Level 2: `@pytest.mark.contract` (the plumbing)
-   **purpose:** to verify the "contracts" between components, primarily the `shape`, `dtype`, and `device` of tensors.
-   **what:** instantiating an `nn.Module`, passing a correctly-shaped dummy tensor through it, and asserting the output tensor's shape is correct.
-   **rules:**
    -   **must** be fast and run on cpu.
    -   **does not** check for numerical correctness, only for plumbing.
    -   instantiates real objects (`nn.Module`, `Dataset`) but uses tiny, fixed data.
-   **default execution:** run constantly during local development.

#### Level 3: `@pytest.mark.regression` (the scientific sanity check)
-   **purpose:** to prevent silent bugs by ensuring the numerical output of a model remains consistent after code changes. this is our most important safeguard.
-   **what:** the "golden tensor" test. a key model is run on a fixed input, and its output logits are compared against a stored, version-controlled "golden" tensor.
-   **rules:**
    -   **can** be slow.
    -   **can** require loading model weights.
    -   the golden tensor is only updated intentionally when a new, better baseline is established.
-   **default execution:** run before merging a feature branch and in continuous integration (ci).

---

### end-to-end evaluation (the application)

e2e evaluation is **not** a `pytest` test. it is a `script` (e.g., `scripts/evaluate.py`).
-   **purpose:** to answer the scientific question, "how good is this model?"
-   **output:** its output is not `pass`/`fail`, but version-controlled artifacts: `.yaml` files with metrics and plots.
-   **execution:** run manually as part of an experiment.

---

### test implementation rules

1.  **always use the aaa pattern:** every test function must be clearly structured into three parts. use comments to enforce this.

    ```python
    def test_feature_with_specific_behavior():
        # 1. Arrange: set up all data and objects. no logic here.
        node = RouteNode(smiles="CCO")
        expected = "(leaf (mol CCO))"

        # 2. Act: call the single method or function being tested. one line.
        result = node.to_sexpr()

        # 3. Assert: check that the outcome is as expected.
        assert result == expected
    ```

2.  **one logical concept per test:** a test function verifies a single behavior. its name should be a descriptive sentence of that behavior (e.g., `test_tokenizer_raises_error_on_unknown_token`).

3.  **multiple asserts are fine for one outcome:** you can have multiple `assert` statements if they are all checking different facets of the same result (e.g., the shape, dtype, and values of a single output tensor).

4.  **test for failure:** use `pytest.raises()` to ensure your code fails correctly on bad input. this is as important as testing for success.

5.  **use fixtures for shared setup:** for any setup logic that is shared across multiple tests (like instantiating a tokenizer with a vocabulary), define it once as a fixture in `tests/conftest.py`.

6.  **test data is small and local:** all data required to run tests lives in `tests/data/`. it should be the smallest possible example that demonstrates the required behavior.
