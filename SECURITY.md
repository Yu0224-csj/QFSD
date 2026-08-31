# Security

Do not report ordinary model bugs as security issues. For vulnerabilities involving arbitrary code execution, unsafe checkpoint loading, or secret leakage, contact the repository maintainer privately before public disclosure.

Checkpoints from untrusted sources can execute arbitrary Python code when loaded with unrestricted `torch.load`. Use only trusted checkpoints.
