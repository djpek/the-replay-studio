"""Where the game and its extracted files are: the same answer the studio gives (crates/studio/src/places.rs), so the tools
work on any PC. LMU_DIR and LMU_ASSETS win, then the studio's 📁 Folders window, then the usual places."""
import json, os, re

HOME = os.path.expanduser("~")
GAME = "steamapps/common/Le Mans Ultimate"
MODELS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))


def _picked(key):
    try:
        return os.path.expanduser(json.load(open(os.path.join(HOME, ".config/lmu-replay-studio/places.json"))).get(key, "").strip())
    except (OSError, ValueError):
        return ""


def game():
    """The Le Mans Ultimate folder, in whichever Steam library it is."""
    if os.environ.get("LMU_DIR") or _picked("game"):
        return os.environ.get("LMU_DIR") or _picked("game")
    steams = [os.path.join(HOME, s) for s in (".steam/debian-installation", ".local/share/Steam", ".steam/steam",
                                              ".var/app/com.valvesoftware.Steam/.local/share/Steam")]
    for s in steams:
        libs = [s]
        try:
            libs += re.findall(r'^\s*"path"\s+"([^"]+)"', open(os.path.join(s, "steamapps/libraryfolders.vdf")).read(), re.M)
        except OSError:
            pass
        for lib in libs:
            if os.path.isdir(os.path.join(lib, GAME)):
                return os.path.join(lib, GAME)
    return os.path.join(steams[0], GAME)


def assets():
    """The extracted game files (lmu-analysis)."""
    return os.path.expanduser(os.environ.get("LMU_ASSETS") or _picked("assets") or "~/lmu-analysis")


def load(path):
    """A list from models/lmu: the full paths in it are those of the PC that made it, so they're turned into this one's."""
    text = open(path).read()
    for key, here in (("lmu-analysis", assets()), ("lmu-replay-studio/models", MODELS)):
        text = re.sub(r'"/(?:[^"\n]*?/)?' + key + r'/', lambda _m, h=here: json.dumps(h)[:-1] + "/", text)
    return json.loads(text)
