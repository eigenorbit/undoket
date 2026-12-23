# Security policy

undoket is an experiment and is not actively maintained. Security fixes are not
guaranteed, and they go into a new release, never into an old one.

Please do not report a security vulnerability in a public GitHub issue. Write to
**info@eigenorbit.com** instead, with what the issue is, what it lets an attacker do, and
the smallest program or command that shows it.

undoket compiles text to circuits and does not run the programs that it reads. The eigenkit
target writes a Python module, so treat a module built from a program you do not trust
like any other generated code.
