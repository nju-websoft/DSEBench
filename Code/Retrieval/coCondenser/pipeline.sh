set -euo pipefail
# ./bert
scripts=$(dirname "$(realpath "$0")")
DATA_SAVE_TO=$1
# ./encoding
ENCODING_SAVE_TO=$2
QRELS=$3

# 5e-6
LEARNING_RATE=$4
# 8
BATCH_SIZE=$5
# 0: grid search, 1: train
MERGE=$6
# 10/20
TOP_K=$7

TRUNCATE_LEN=512
CONDENSER_MODEL_NAME=Luyu/co-condenser-marco-retriever
# prepare query data
python "$scripts"/build_query.py --save_to "$DATA_SAVE_TO" --qrels "$QRELS" --merge_valid "$MERGE"

# encode and search train set with coCondenser model to supplement negatives
bash "$scripts"/encode_and_search.sh \
  "$DATA_SAVE_TO"/corpus \
  "$DATA_SAVE_TO"/query/train.query.json \
  "$ENCODING_SAVE_TO"/initial/corpus \
  "$ENCODING_SAVE_TO"/initial/query/train.pt \
  "$CONDENSER_MODEL_NAME" \
  "$TRUNCATE_LEN" \
  initial.rank.tsv \
  100

# prepare train data
python "$scripts"/build_train.py --save_to "$DATA_SAVE_TO" --qrels "$QRELS" --merge_valid "$MERGE" --hn_file initial.rank.tsv

# fine-tuning stage 1
python "$scripts"/check.py "$QRELS" "$MERGE" s1
bash "$scripts"/fine_tuning.sh ./retriever_model_s1 "$CONDENSER_MODEL_NAME" "$DATA_SAVE_TO"/train "$LEARNING_RATE" "$BATCH_SIZE" "$TRUNCATE_LEN"
sha256sum "$PWD/retriever_model_s1/model.safetensors" > retriever_model_s1/SHA256SUMS

# prepare hn data
bash "$scripts"/encode_and_search.sh \
  "$DATA_SAVE_TO"/corpus \
  "$DATA_SAVE_TO"/query/train.query.json \
  "$ENCODING_SAVE_TO"/s1/corpus \
  "$ENCODING_SAVE_TO"/s1/query/train.pt \
  ./retriever_model_s1 \
  "$TRUNCATE_LEN" \
  hn.rank.tsv \
  1000
python "$scripts"/build_hn.py --hn_file hn.rank.tsv --save_to "$DATA_SAVE_TO" --truncate "$TRUNCATE_LEN" --qrels "$QRELS" --merge_valid "$MERGE"

# Include ordinary training examples alongside hard negatives.
cp "$DATA_SAVE_TO"/train/*.json "$DATA_SAVE_TO"/train-hn/

# fine-tuning stage 2
python "$scripts"/check.py "$QRELS" "$MERGE" s2
bash "$scripts"/fine_tuning.sh ./retriever_model_s2 "$CONDENSER_MODEL_NAME" "$DATA_SAVE_TO"/train-hn "$LEARNING_RATE" "$BATCH_SIZE" "$TRUNCATE_LEN"
sha256sum "$PWD/retriever_model_s2/model.safetensors" > retriever_model_s2/SHA256SUMS
python "$scripts"/verify.py

# encode and search dev set with fine-tuing model
bash "$scripts"/encode_and_search.sh \
  "$DATA_SAVE_TO"/corpus \
  "$DATA_SAVE_TO"/query/dev.query.json \
  "$ENCODING_SAVE_TO"/corpus-s2 \
  "$ENCODING_SAVE_TO"/query-s2/qry.pt \
  ./retriever_model_s2 \
  "$TRUNCATE_LEN" \
  dev.rank.tsv \
  "$TOP_K"
