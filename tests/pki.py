"""Throwaway certificates for the mutual TLS tests, made with the openssl command line."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

EC = ["-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes"]
SAN = "subjectAltName=DNS:localhost,IP:127.0.0.1"


def _run(*args, cwd: Path):
    subprocess.run(["openssl", *args], cwd=cwd, check=True, capture_output=True)


@dataclass(frozen=True)
class Cert:
    crt: str
    key: str


class Authority:
    def __init__(self, root: Path, name: str):
        self.root, self.name = root, name
        root.mkdir(parents=True, exist_ok=True)
        _run(
            "req", "-x509", *EC, "-keyout", f"{name}.key", "-out", f"{name}.crt",
            "-subj", f"/CN={name}", "-days", "2",
            "-addext", "basicConstraints=critical,CA:TRUE",
            "-addext", "keyUsage=critical,keyCertSign,cRLSign",
            "-addext", "subjectKeyIdentifier=hash",
            cwd=root,
        )  # fmt: skip
        self.ca = str(root / f"{name}.crt")

    def issue(
        self,
        name: str,
        *,
        server: bool,
        expired: bool = False,
        uri: str | None = None,
        cn: str | None = None,
    ) -> Cert:
        usage = "serverAuth" if server else "clientAuth"
        # key identifiers: a strict verifier (ssl.create_default_context) wants them
        san = f"subjectAltName=URI:{uri}" if uri else SAN
        ext = "\n".join(
            [san, f"extendedKeyUsage={usage}"]
            + ["authorityKeyIdentifier=keyid", "subjectKeyIdentifier=hash"]
        )
        (self.root / f"{name}.ext").write_text(ext)
        dates = (
            ["-not_before", "20200101000000Z", "-not_after", "20200102000000Z"]
            if expired
            else ["-days", "1"]
        )
        subj = "/CN=" + (cn or name).replace("/", "\\/")  # openssl: a slash in a value is escaped
        _run("req", *EC, "-keyout", f"{name}.key", "-out", f"{name}.csr", "-subj", subj,
             cwd=self.root)  # fmt: skip
        _run(
            "x509", "-req", "-in", f"{name}.csr", "-CA", f"{self.name}.crt",
            "-CAkey", f"{self.name}.key", "-CAcreateserial", "-out", f"{name}.crt",
            "-extfile", f"{name}.ext", *dates,
            cwd=self.root,
        )  # fmt: skip
        return Cert(str(self.root / f"{name}.crt"), str(self.root / f"{name}.key"))


@dataclass(frozen=True)
class Pki:
    """ca signs the good server and client; other signs the strangers."""

    ca: str
    server: Cert
    client: Cert
    other_ca: str
    other_client: Cert  # valid, but signed by other_ca
    other_server: Cert  # valid, but signed by other_ca
    expired_client: Cert  # signed by ca, expired in 2020
    root: Path
    good: Authority

    def client_with(self, name: str, *, uri: str | None = None, cn: str | None = None) -> Cert:
        """A client cert signed by ca: URI SAN `uri` (else the DNS/IP SAN), subject CN `cn`."""
        return self.good.issue(name, server=False, uri=uri, cn=cn)


def make_pki(root: Path) -> Pki:
    good, other = Authority(root / "good", "ca"), Authority(root / "other", "other")
    return Pki(
        ca=good.ca,
        server=good.issue("server", server=True),
        client=good.issue("client", server=False),
        other_ca=other.ca,
        other_client=other.issue("stranger", server=False),
        other_server=other.issue("stranger-server", server=True),
        expired_client=good.issue("expired", server=False, expired=True),
        root=root,
        good=good,
    )
