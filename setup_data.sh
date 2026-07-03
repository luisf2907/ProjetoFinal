#!/bin/bash
# Baixa e extrai o Google Speech Commands v2.
# Rode uma vez antes do primeiro treino.
set -e
cd "$(dirname "$0")/data"
if [ -d "speech_commands" ] && [ "$(ls -A speech_commands)" ]; then
    echo "Dataset já presente em data/speech_commands/. Nada a fazer."
    exit 0
fi
echo "Baixando Speech Commands v2 (~2.3GB)..."
wget http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz
mkdir -p speech_commands
echo "Extraindo..."
tar -xzf speech_commands_v0.02.tar.gz -C speech_commands
rm speech_commands_v0.02.tar.gz
echo "Pronto: $(ls speech_commands/ | wc -l) entradas em data/speech_commands/"
