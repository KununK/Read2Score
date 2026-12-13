"""Accept ordinary Bash pipelines of static viewers. Never run repository interpreters."""
import re
import shlex
from pathlib import PurePosixPath
from tree_sitter import Language, Parser
import tree_sitter_bash

LANGUAGE = Language(tree_sitter_bash.language())
VIEWERS = {'ls','pwd','cd','find','grep','rg','git','sed','nl','head','tail','cat','wc','sort','uniq',
           'cut','tr','echo','printf','true','false','basename','dirname','awk'}
SAFE_GIT = {'ls-files','grep','log','show','status','ls-tree','rev-parse','diff','blame'}
FIND = {'-type','-name','-iname','-path','-ipath','-maxdepth','-mindepth','-not','-or','-and',
        '-a','-o','-print','-print0','-prune','-regex','-iregex','-iwholename','-wholename','-size','-empty'}
SED_PRINT = re.compile(r'(?:(?:(?:\d+|\$)(?:,(?:\d+|\$))?|/[^/\n]+/(?:,/(?:[^/\n]+)/)?)?[pqd];?\s*)+')
GROUPS = {'program','list','pipeline','subshell_statement','compound_statement'}
ATOMS = {'word','number','raw_string','string','concatenation','string_content'}
def safe_arg(node):
    if node.type not in ATOMS or any(not safe_arg(c) for c in node.named_children):
        return False
    return True

def viewer(name, args):
    if name not in VIEWERS:
        return False
    for v in args:
        if '\x00' in v or '..' in PurePosixPath(v).parts or v.startswith(('~','@/')):
            return False
        if v.startswith('/') and not (v=='/testbed' or v.startswith('/testbed/') or name=='sed' and SED_PRINT.fullmatch(v)):
            return False
    if name=='cd':
        return len(args)==1 and args[0] not in ('','-')
    if name=='find':
        return all(v in FIND for v in args if v.startswith('-'))
    if name=='rg':
        return all(re.fullmatch(r'-(?:[a-zA-Z0-9]+|-(?:files|line-number|glob|no-heading|with-filename|ignore-case|type|type-list|fixed-strings|hidden|context|after-context|before-context|max-count|count|no-filename|files-with-matches)(?:=.*)?)',v) for v in args if v.startswith('-') and v!='--')
    if name=='git':
        if args[:2]==['-C','/testbed']:args=args[2:]
        if not args or args[0] not in SAFE_GIT:return False
        if args[0]=='grep' and any(v.startswith('-O') for v in args[1:]):return False
        # Permit common presentation flags. External helpers, config overrides, output files
        # and text conversions are outside the static reader tool surface.
        return all(re.fullmatch(r'-(?:[A-Za-z0-9]+|-(?:oneline|stat|no-patch|name-only|name-status|short|porcelain|decorate|no-decorate|format(?:=.*)?|pretty(?:=.*)?|date(?:=.*)?|max-count(?:=.*)?|no-color|all|abbrev-commit|no-ext-diff|no-textconv|no-renames|unified(?:=\d+)?|cached|show-current|show-toplevel|fixed-strings|full-tree|full-name|count))',v) for v in args[1:] if v.startswith('-') and v!='--')
    if name=='sed':
        # Print address/range only. Use grep for content transformations.
        while args and args[0] in ('-n','-En','-nE','-E','-e','-ne'):
            args=args[1:]
        return bool(args) and bool(SED_PRINT.fullmatch(args[0])) and all(not v.startswith('-') for v in args[1:])
    if name=='awk':
        return bool(args) and bool(re.fullmatch(r"\s*(?:NR|FNR)\s*(?:>=?|==)\s*\d+\s*(?:&&\s*(?:NR|FNR)\s*<=?\s*\d+\s*)?(?:\{\s*print(?:\s+\$0)?\s*\})?\s*",args[0])) and all(not v.startswith('-') for v in args[1:])
    if name=='sort':
        return all(re.fullmatch(r'-[nrufbgVk0-9,.]+',v) for v in args if v.startswith('-') and v!='--')
    if name=='printf':
        return bool(args) and args[0] not in ('-v','--help') and not args[0].startswith('-v')
    return True

def permits(source):
    raw=source.encode()
    tree=Parser(LANGUAGE).parse(raw)
    def check(node):
        if node.has_error:return False
        if node.type=='comment':return True
        if node.type in GROUPS:
            return all(check(c) if c.is_named else c.type in ('&&','||','|',';','(',')','{','}') for c in node.children)
        if node.type=='redirected_statement':
            return all(check(c) for c in node.named_children)
        if node.type=='file_redirect':
            return bool(re.fullmatch(rb'(?:[12]?>\s*/dev/null|2>&1)',raw[node.start_byte:node.end_byte]))
        if node.type!='command':return False
        cmd=node.child_by_field_name('name')
        if cmd is None:return False
        name=raw[cmd.start_byte:cmd.end_byte].decode()
        atoms=[c for c in node.named_children if c!=cmd]
        if any(not safe_arg(c) for c in atoms):return False
        try:
            args=[shlex.split(raw[c.start_byte:c.end_byte].decode(),posix=True) for c in atoms]
        except ValueError:return False
        if any(len(a)!=1 for a in args):return False
        # Globs expanding into options must not add flags to executable helpers.
        return viewer(name,[a[0] for a in args])
    return bool(source.strip()) and check(tree.root_node)

