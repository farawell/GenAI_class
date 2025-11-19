#!/usr/bin/env python3
"""
interactive_distilgpt2.py

터미널에서 distilgpt2를 인터랙티브하게 사용하는 예제.
사용자가 입력한 프롬프트를 이어서 문장을 생성한다.
종료하려면 'quit' 또는 'exit' 입력.
"""

from transformers import pipeline, set_seed

def main():
    print("=" * 60)
    print("  distilgpt2 인터랙티브 텍스트 생성기")
    print("  프롬프트를 입력하면 이어서 문장을 생성합니다.")
    print("  종료하려면 'quit' 또는 'exit'를 입력하세요.")
    print("=" * 60)

    # 재현성(같은 시드 → 같은 결과)
    set_seed(42)

    # text-generation 파이프라인 생성
    generator = pipeline(
        "text-generation",
        model="distilgpt2"  # 첫 실행 시 자동 다운로드 후 캐시에 저장
    )

    while True:
        try:
            prompt = input("\n[당신] >>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n종료합니다.")
            break

        if prompt.lower() in {"quit", "exit"}:
            print("종료합니다.")
            break

        if not prompt:
            print("빈 문장은 생성하지 않아요. 다시 입력해 주세요!")
            continue

        # 텍스트 생성
        outputs = generator(
            prompt,
            max_length=60,      # 전체 길이(프롬프트 포함)
            num_return_sequences=1,
            do_sample=True,     # 샘플링으로 다양하게
            top_k=50,           # 상위 k개 후보에서만 샘플
            top_p=0.95,         # nucleus sampling (상위 누적확률 95%)
            temperature=0.8     # 1보다 작으면 보수적, 크면 더 랜덤
        )

        text = outputs[0]["generated_text"]

        # 프롬프트 부분은 그대로고, 그 뒤에 이어진 부분만 보고 싶을 수도 있음
        # 하지만 중학생 수업에서는 전체를 그냥 보여주는 게 직관적이므로 그대로 출력.
        print("\n[AI] >>> " + text)

if __name__ == "__main__":
    main()