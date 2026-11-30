# NCSreborn : environnement de travail, pour Git Bash.
#   source env.sh     puis les commandes du README (meme que env.cmd, avec des / dans les chemins)
# Sans la cle ni Docker : ajouter avant  export NCS1_MOCK=1   (onnxruntime joue la cle).
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here" || return 1
if [ -f .venv/Scripts/activate ]; then
  source .venv/Scripts/activate
else
  echo "Lancez setup.cmd d'abord." >&2
fi
