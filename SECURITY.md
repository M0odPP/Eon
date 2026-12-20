# Security

## Reporting a problem

The most serious bugs in Eon are soundness bugs: programs that the compiler accepts although they break a guarantee of the language. Examples are

- a reference or a `linear` value that escapes the checks,
- an index or a calculation that the verifier wrongly proves to be safe,
- raw pointers or assembly in a file that is not a `.hal.eon` file,
- more stack use than `@stack(N)` allows,
- an incremental build that uses outdated code.

Please check the [known limitations](README.md#known-limitations) first, then open an issue with the **Soundness bug** form. Include

- a small program that shows the problem,
- the version of the compiler (`git rev-parse HEAD`) and the options you used,
- what you expected, if possible with the error code, for example `E0118`.

If the problem should not be public yet, open an issue without the details and ask for a private way to send them.

## What to expect

Eon is experimental and has not been audited. The compiler is tested with a bootstrap, regression tests and two fuzzers, but known gaps remain. Do not rely on it where a bug could harm people or expose data.

`eon build --audit-tcb` lists the unsafe code of a program, which is the part that the compiler cannot check.
