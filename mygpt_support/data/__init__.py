"""mygpt_support.data — vendored tiny datasets (PROVIDED).

Nothing here is learner-owned. ``tinyshakespeare.txt`` is the public-domain text of
Shakespeare's plays as used in Karpathy's char-rnn (1,115,394 characters, 65 distinct
characters). Source:
https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
SHA-256: 86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed

``names.txt`` is the list of 32,033 lowercase first names from Karpathy's makemore
(228,145 bytes, one name per line, no trailing newline, characters a-z only). Source:
https://raw.githubusercontent.com/karpathy/makemore/master/names.txt
(makemore master at commit 988aa59e4d8fefa526d06f3b453ad116258398d4; the file was last
changed in commit 8f79bd0126eaef5eb82d346c9f85ae20ea1c476a). Downloaded 2026-10-13.
SHA-256: 0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d
"""

from pathlib import Path

_HERE = Path(__file__).resolve().parent


def load_tinyshakespeare() -> str:  # PROVIDED — do not edit
    """Return the full tiny Shakespeare text as one Python string."""
    return (_HERE / "tinyshakespeare.txt").read_text(encoding="utf-8")


def load_names() -> list[str]:  # PROVIDED — do not edit
    """Return the 32,033 names of ``names.txt`` as a list of lowercase strings, in file order."""
    return (_HERE / "names.txt").read_text(encoding="utf-8").splitlines()
