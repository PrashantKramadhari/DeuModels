"""Try the omni model on every input kind and save its spoken answers as mp3 (English prompts only).
    python scripts/omni/eval_omni.py                 # mode 0: text -> text + speech
    python scripts/omni/eval_omni.py --mode -1       # all: 0 text, 1 multi-turn, 2 audio, 3 voice clone, 4 image, 5 mix
Weights: out/omni/<weight>_768.pth. Test inputs: dataset/omni/eval_omni. Output: eval_out/omni/output_audio.
"""
import argparse
import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # every default path is relative to the project root
import random
import time
import warnings
import torch
import soundfile as sf
from PIL import Image
from pydub import AudioSegment
from transformers import AutoTokenizer, AutoModelForCausalLM, MimiModel
from model.omni import DeuOmni, OmniConfig
from dataset.omni.omni_dataset import OmniDataset
from trainer.common.trainer_utils import setup_seed
from trainer.omni.omni_utils import log_model_params
warnings.filterwarnings('ignore')


def init_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    if os.path.basename(os.path.normpath(args.load_from)) == 'model':
        moe_suffix = '_moe' if args.use_moe else ''
        ckp = f'{args.save_dir}/{args.weight}_{args.hidden_size}{moe_suffix}.pth'
        model = DeuOmni(
            OmniConfig(
                hidden_size=args.hidden_size, 
                num_hidden_layers=args.num_hidden_layers, 
                use_moe=bool(args.use_moe)
            ),
            audio_encoder_path="model/pretrained/SenseVoiceSmall",
            vision_model_path="model/pretrained/siglip2-base-p32-256-ve"
        )
        model.load_state_dict(torch.load(ckp, map_location=args.device), strict=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
        model.audio_encoder, model.audio_processor = DeuOmni.load_sensevoice("model/pretrained/SenseVoiceSmall")
        model.vision_encoder, model.vision_processor = DeuOmni.load_vision("model/pretrained/siglip2-base-p32-256-ve")
    log_model_params(model)
    if model.audio_encoder is not None: model.audio_encoder.to(args.device)
    if model.vision_encoder is not None: model.vision_encoder.to(args.device)
    model.mimi_model = MimiModel.from_pretrained("model/pretrained/mimi").eval()
    return model.half().eval().to(args.device), tokenizer


def eval_sample(model, tokenizer, args, idx, prompt, audio_inputs, output_name, pixel_values=None, history=None, audio_lens=None, ref_codes=None, spk_emb=None):
    messages = (history or []) + [{"role": "user", "content": prompt}]
    inputs_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, open_thinking=bool(args.open_thinking))
    x = torch.tensor(tokenizer(inputs_text).data['input_ids'], dtype=torch.long, device=args.device)[None, ...]

    audio_frames = []
    with torch.no_grad():
        res_y = model.generate(x, tokenizer.eos_token_id, max_new_tokens=args.max_new_tokens,
                               temperature=args.temperature, top_p=args.top_p, stream=True,
                               return_audio_codes=True, open_thinking=bool(args.open_thinking),
                               audio_inputs=audio_inputs, audio_lens=audio_lens, pixel_values=pixel_values,
                               ref_codes=ref_codes, spk_emb=spk_emb)
        print('📒 [Thinker]: ', end='', flush=True)
        history_idx = 0
        for y, audio_frame in res_y:
            if y is not None:
                answer = tokenizer.decode(y[0].tolist(), skip_special_tokens=True)
                if answer and answer[-1] != '�':
                    print(answer[history_idx:], end='', flush=True)
                    history_idx = len(answer)
            if audio_frame:
                audio_frames.append(audio_frame)
        print()

        if audio_frames:
            print(f'🎹 [Talker]: {len(audio_frames)} frames', end=" ")
            if args.decode_audio:
                try:
                    codes = [f for f in audio_frames if f and len(f) == 8]
                    if not codes:
                        print('⚠️  Generated Mimi codes are empty, skipping save.')
                        return
                    mimi_codes = torch.tensor(codes, dtype=torch.long).T.unsqueeze(0).to(args.device)
                    filtered = torch.where(mimi_codes >= 2049, torch.zeros_like(mimi_codes), mimi_codes)
                    audio = model.mimi_model.decode(filtered).audio_values
                    output_path = os.path.join(args.output_dir, output_name)
                    wav_path = output_path.rsplit('.', 1)[0] + '.wav'
                    sf.write(wav_path, audio.squeeze().float().cpu().numpy(), 24000)
                    AudioSegment.from_wav(wav_path).export(output_path, format='mp3', bitrate='64k')
                    os.remove(wav_path)
                    print(f'| Audio decoded to: {output_path}')
                except Exception as e:
                    print(f'⚠️  Failed to save audio: {str(e)}')
            else:
                print("(decode_audio=off)\n")


def main():
    parser = argparse.ArgumentParser(description="DeuModels-O evaluation")
    parser.add_argument('--load_from', default='model', type=str, help="Model load path (model = native torch weights)")
    parser.add_argument('--save_dir', default='out/omni', type=str, help="Model weights directory")
    parser.add_argument('--weight', default='sft_omni', type=str, help="Weight name prefix")
    parser.add_argument('--hidden_size', default=768, type=int, help="Hidden size")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="Number of hidden layers")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE architecture")
    parser.add_argument('--max_new_tokens', default=512, type=int, help="Max generation length")
    parser.add_argument('--temperature', default=0.7, type=float, help="Thinker sampling temperature")
    parser.add_argument('--top_p', default=0.85, type=float, help="nucleus sampling threshold")
    parser.add_argument('--output_dir', default='eval_out/omni/output_audio/', type=str, help="Output audio directory")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="Device")
    parser.add_argument('--audio_dir', default='dataset/omni/eval_omni/', type=str, help="Test audio directory")
    parser.add_argument('--image_dir', default='dataset/omni/eval_omni/', type=str, help="Test image directory")
    parser.add_argument('--open_thinking', default=0, type=int, help="Enable thinking mode (0=no, 1=yes) (audio output disabled in thinking mode)")
    parser.add_argument('--decode_audio', default=1, type=int, help="Decode audio output (0=no, 1=yes)")
    parser.add_argument('--mode', default='0', type=str, help="Eval mode: -1=all 0=text 1=multi 2=audio 3=clone 4=image 5=mix (comma-combined, e.g. 2,5)")
    args = parser.parse_args()
    modes = set(args.mode.replace(',', '').replace('-1', '012345'))
    
    os.makedirs(args.output_dir, exist_ok=True)
    model, tokenizer = init_model(args)
    setup_seed(int(time.time()) % 31415926)

    if '0' in modes:
        print('\n\n==================== text -> {text, audio} ====================')
        test_prompts_en = [
            "Tell me an interesting fact about space.", "How do I make a cup of coffee?", "What's the weather like today?",
            "Will it rain tomorrow?", "Tell me a joke.", "Can you sing a song for me?", "Please introduce yourself."
        ]
        test_prompts = test_prompts_en
        for idx, prompt in enumerate(test_prompts):
            print(f'\n📝 [text-{idx+1}]: {prompt}')
            eval_sample(model, tokenizer, args, idx, prompt, None, f"text-{idx:02d}.mp3")

    if '1' in modes:
        print('\n\n==================== multi-turn -> {text, audio} ====================')
        multi_turn_tests_en = [
            {
                "history": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hello! How can I help you?"}
                ],
                "prompt": "I want to find something to do. Do you have any suggestions?"
            },
            {
                "history": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hello! How can I help you?"},
                    {"role": "user", "content": "I want to find something to do. Do you have any suggestions?"},
                    {"role": "assistant", "content": "You can listen to music or read a book to relax a little."}
                ],
                "prompt": "Okay, I will try that. Thank you."
            }
        ]
        multi_turn_tests = multi_turn_tests_en
        for idx, test in enumerate(multi_turn_tests):
            print(f'\n💬 [multi-{idx+1}]')
            for msg in test["history"]: print(f'   {msg["role"]}: {msg["content"]}')
            print(f'   user: {test["prompt"]}')
            eval_sample(model, tokenizer, args, idx, test["prompt"], None, f"multi-{idx:02d}.mp3", history=test["history"])

    if '2' in modes:
        print('\n\n==================== audio -> {text, audio} ====================')
        audio_files_en = sorted([f for f in os.listdir(args.audio_dir) if f.startswith('audio-en-') and f.lower().endswith(('.mp3', '.wav'))])
        audio_files = audio_files_en
        for idx, audio_file in enumerate(audio_files):
            print(f'\n🎤 [audio-{idx+1}]: {audio_file}')
            mel, valid_len = OmniDataset.process_audio(os.path.join(args.audio_dir, audio_file), model.audio_processor)
            audio_inputs = mel.unsqueeze(0).to(args.device)
            audio_lens = torch.tensor([valid_len], device=args.device)
            audio_token_len = valid_len or 1
            prompt = model.config.audio_special_token * audio_token_len
            eval_sample(model, tokenizer, args, idx, prompt, audio_inputs, f"audio-{idx:02d}-{os.path.splitext(audio_file)[0]}.mp3", audio_lens=audio_lens)

    if '3' in modes:
        print('\n\n==================== clone voice -> {text, audio} ====================')
        clone_prompts_en = ["Hello, please introduce yourself.", "What's the weather like today?", "Tell me a joke."]
        clone_prompts = clone_prompts_en
        voices_pt = os.path.join('model', 'pretrained', 'speaker', 'voices_unseen.pt')
        voices = [('default', None, None)]
        if os.path.exists(voices_pt):
            voice_data = torch.load(voices_pt, map_location=args.device)
            for speaker, v in sorted(voice_data.items()):
                rc = v['ref_codes'].unsqueeze(0).to(args.device)
                se = v['spk_emb'].half().unsqueeze(0).to(args.device) if 'spk_emb' in v else None
                voices.append((speaker, rc, se))
        for speaker, rc, se in voices:
            info = f'ref_codes: {rc.shape[2]} frames, spk_emb: {"+" if se is not None else "-"}' if rc is not None else ('spk_emb only' if se is not None else 'default')
            print(f'\n🎵 [clone: {speaker}] {info}')
            for idx, prompt in enumerate(clone_prompts):
                print(f'  📝 [text-{idx+1}]: {prompt}')
                history = [{"role": "system", "content": "You are a professional voice assistant. Answer the user's questions in the given voice. Answer in detail and give useful information."}]
                eval_sample(model, tokenizer, args, idx, prompt, None, f"clone-{speaker}-{idx:02d}.mp3", ref_codes=rc, history=history, spk_emb=se)

    if '4' in modes:
        print('\n\n==================== image -> {text, audio} ====================')
        image_files = sorted([f for f in os.listdir(args.image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        for idx, image_file in enumerate(image_files):
            print(f'\n🖼️ [image-{idx+1}]: {image_file}')
            image = Image.open(os.path.join(args.image_dir, image_file)).convert('RGB')
            pixel_values = {k: v.to(args.device) for k, v in model.vision_processor(images=image, return_tensors="pt").items()}
            prompts = ["Please describe this image."]
            for lang_idx, prompt_text in enumerate(prompts):
                prompt = prompt_text + "\n\n" + model.config.image_special_token * model.config.image_token_len
                eval_sample(model, tokenizer, args, idx, prompt, None, f"image-{idx:02d}-{lang_idx}-{os.path.splitext(image_file)[0]}.mp3", pixel_values=pixel_values)

    if '5' in modes:
        print('\n\n==================== text+audio+image -> {text, audio} ====================')
        img_audio_files = sorted([f for f in os.listdir(args.audio_dir) if f.startswith('img-') and f.lower().endswith(('.mp3', '.wav'))])
        image_files = sorted([f for f in os.listdir(args.image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        text_hints = ["Please answer me: "]
        for idx, image_file in enumerate(image_files):
            audio_file = random.choice(img_audio_files)
            image = Image.open(os.path.join(args.image_dir, image_file)).convert('RGB')
            pixel_values = {k: v.to(args.device) for k, v in model.vision_processor(images=image, return_tensors="pt").items()}
            for lang_idx, text_hint in enumerate(text_hints):
                print(f'\n🌀 [mix-{idx+1}-{lang_idx}]: {text_hint} | {audio_file} | {image_file}')
                mel, valid_len = OmniDataset.process_audio(os.path.join(args.audio_dir, audio_file), model.audio_processor)
                audio_inputs = mel.unsqueeze(0).to(args.device)
                audio_lens = torch.tensor([valid_len], device=args.device)
                audio_token_len = valid_len or 1
                prompt = text_hint + model.config.audio_special_token * audio_token_len + "\n\n" + model.config.image_special_token * model.config.image_token_len
                eval_sample(model, tokenizer, args, idx, prompt, audio_inputs, f"mix-{idx:02d}-{lang_idx}-{os.path.splitext(image_file)[0]}.mp3", pixel_values=pixel_values, audio_lens=audio_lens)


if __name__ == "__main__":
    main()

