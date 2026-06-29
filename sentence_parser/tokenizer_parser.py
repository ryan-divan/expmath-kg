import argparse
import os
import sys
import json 

import nltk
from nltk.tokenize.punkt import PunktSentenceTokenizer, PunktParameters

if len(sys.argv) < 2:
    print("Usage: python sentence_parser.py <path_to_tex_file>")
    sys.exit(1)

file = sys.argv[1]

with open(file, "r", encoding="utf-8") as tex_file:
    content = tex_file.read()

tokenizer = PunktSentenceTokenizer()

sys.stdout.write('\n-----\n'.join(tokenizer.tokenize(content.strip())))