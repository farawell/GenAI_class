#!/usr/bin/env python3
"""
creative_distilgpt2_lab.py

distilgpt2를 활용한 간단한 생성형 AI 실험실.
터미널에서 다음 3가지 모드를 체험할 수 있다.

1) 스토리 공동 작가 모드
2) 밈 캡션(짤 문구) 생성기
3) 미래 뉴스 헤드라인 생성기

종료: 메뉴에서 0 선택
"""

from transformers import pipeline, set_seed

# 전역으로 한 번만 로딩 (속도, 메모리 절약)
set_seed(42)
generator = pipeline(
    "text-generation",
    model="distilgpt2"  # 첫 실행 시 자동 다운로드
)

# 공통 설정
GEN_CONFIG = dict(
    max_length=80,        # 한 번에 최대 토큰 길이 (프롬프트 포함)
    num_return_sequences=1,
    do_sample=True,
    top_k=50,
    top_p=0.95,
    temperature=0.9
)


def generate_text(prompt: str, max_length: int = 80) -> str:
    """distilgpt2로 텍스트 생성하는 헬퍼 함수."""
    outputs = generator(prompt, max_length=max_length, **GEN_CONFIG)
    return outputs[0]["generated_text"]


def mode_story_cowriter():
    """모드 1: 스토리 공동 작가."""
    print("\n=== 모드 1: 스토리 공동 작가 ===")
    genre = input("장르를 적어보세요 (예: fantasy, SF, school life): ").strip() or "fantasy"
    hero = input("주인공 이름을 적어보세요: ").strip() or "Alex"
    setting = input("배경 장소를 적어보세요 (예: Seoul, space, 학교 옥상): ").strip() or "school"

    # 기본 프롬프트 템플릿
    prompt = (
        f"Write a short {genre} story about a character named {hero} in {setting}. "
        f"The story begins like this:\n"
    )

    story = generate_text(prompt, max_length=100)
    print("\n[AI가 시작한 이야기]\n")
    print(story)
    print("\n이제 이 이야기를 이어가 봅시다!")
    print("엔터(Enter)를 누르면 AI가 이어서 쓰고, 'me'를 입력하면 내가 이어서 씁니다.")
    print("'end'를 입력하면 스토리를 마치고 메인 메뉴로 돌아갑니다.")

    # story 전체를 계속 이어붙인다.
    while True:
        cmd = input("\n다음 행동 (Enter / me / end): ").strip().lower()

        if cmd == "end":
            print("\n[최종 스토리]\n")
            print(story)
            print("\n이야기를 마쳤습니다. 메인 메뉴로 돌아갑니다.")
            break

        elif cmd == "me":
            user_sentence = input("당신이 이어서 쓸 문장을 입력하세요:\n>>> ").strip()
            if user_sentence:
                story += "\n" + user_sentence
                print("\n[현재까지의 이야기]\n")
                print(story)
            else:
                print("빈 문장은 추가하지 않았어요.")

        else:  # Enter → AI가 이어 쓰기
            # 너무 길어지는 것을 막기 위해 마지막 500 글자만 프롬프트로 사용
            prompt_for_ai = story[-500:]
            continuation = generate_text(prompt_for_ai, max_length=150)

            # continuation에는 prompt_for_ai가 앞부분으로 다시 들어가 있으므로 잘라낸 뒤 추가
            new_part = continuation[len(prompt_for_ai):]
            story += new_part

            print("\n[AI가 이어 쓴 부분]\n")
            print(new_part.strip())
            print("\n[현재까지의 이야기]\n")
            print(story)


def mode_meme_caption():
    """모드 2: 밈(짤) 캡션 생성기."""
    print("\n=== 모드 2: 밈 캡션 생성기 ===")
    print("예: '수학 시험 전날 밤', '와이파이 끊겼을 때' 같은 상황을 입력해보세요.")
    topic = input("밈 상황/주제를 적어보세요: ").strip()
    if not topic:
        print("주제가 비어 있어요. 메인 메뉴로 돌아갑니다.")
        return

    prompt = (
        f"Create a short, funny meme caption in one sentence about this situation:\n"
        f"\"{topic}\".\nCaption:"
    )

    caption = generate_text(prompt, max_length=60)
    print("\n[AI 밈 캡션]\n")
    print(caption)


def mode_future_headline():
    """모드 3: 미래 뉴스 헤드라인 생성기."""
    print("\n=== 모드 3: 미래 뉴스 헤드라인 생성기 ===")
    print("예: 'AI in schools', 'climate change', 'K-pop', 'Mars travel' 같은 주제를 입력해보세요.")
    topic = input("미래 뉴스의 주제를 적어보세요: ").strip()
    if not topic:
        print("주제가 비어 있어요. 메인 메뉴로 돌아갑니다.")
        return

    prompt = (
        f"In the year 2050, a surprising news headline about {topic} appears on the internet. "
        f"The headline is:\n"
    )

    headline = generate_text(prompt, max_length=40)
    print("\n[AI가 만든 2050년 뉴스 헤드라인]\n")
    print(headline)


def main():
    print("=" * 60)
    print("   distilgpt2 창작 실험실 (Generative AI Playground)")
    print("   - 1: 스토리 공동 작가")
    print("   - 2: 밈 캡션(짤 문구) 생성기")
    print("   - 3: 미래 뉴스 헤드라인 생성기")
    print("   - 0: 종료")
    print("=" * 60)

    while True:
        choice = input("\n메뉴 번호를 선택하세요 (0~3): ").strip()

        if choice == "0":
            print("프로그램을 종료합니다.")
            break
        elif choice == "1":
            mode_story_cowriter()
        elif choice == "2":
            mode_meme_caption()
        elif choice == "3":
            mode_future_headline()
        else:
            print("잘못된 입력입니다. 0~3 중에서 선택해주세요.")


if __name__ == "__main__":
    main()