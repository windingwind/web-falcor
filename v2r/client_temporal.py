"""Compatibility shim: the temporal client is now part of client.py (unified driver). Old default port 8771 kept."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import client as C
from client import call, add_pass, decode, to_input, srgb, save_png, Timer, post, reload_page, seq_begin, seq_step, seq_end  # noqa: F401

C.API = os.environ.get("V2R_API", "http://127.0.0.1:8771")
