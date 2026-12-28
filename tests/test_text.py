import pytest

from komodo_tts import text as T


@pytest.mark.parametrize("written, spoken", [
    ("It cost $4.74, or $0.05.", "It cost four dollars and seventy-four cents, or five cents."),
    ("$3.5 million and £1", "three point five million dollars and one pound"),
    ("In 1995, 2008 and 2026", "In nineteen ninety-five, two thousand and eight and twenty twenty-six"),
    ("at 7:40 pm or 5:30", "at seven forty P M or five thirty"),
    ("The 21st of May, May 3rd", "The twenty-first of May, May third"),
    ("1,234 people, 11.4x faster", "one thousand two hundred and thirty-four people, eleven point four times faster"),
    ("-5°C at 100 km/h", "minus five degrees Celsius at one hundred kilometers per hour"),
    ("Dr. Smith vs. Mr. Jones", "Doctor Smith versus Mister Jones"),
    ("the 1990s", "the nineteen nineties"),
    ("pages 10-12", "pages ten to twelve"),
    ("see github.com/me", "see github dot com slash me"),
    ("well-known and self-made", "well-known and self-made"),
])
def test_normalize(written, spoken):
    assert T.normalize(written) == spoken


def said(text):
    return [v for k, v in T.split(text) if k == "say"]


def test_sentences():
    assert said("Dr. Smith left. J. R. Jones stayed! Why?") == ["Doctor Smith left.", "J. R. Jones stayed!", "Why?"]
    assert said('"Is it?" he said. "Yes." Then he left.') == ['"Is it?" he said.', '"Yes."', "Then he left."]
    assert said("Well... maybe. It was 3.5 or so.") == ["Well... maybe.", "It was three point five or so."]
    assert said("A wrapped line\nthat goes on for quite a while, well past any heading, and only then\nstops.") == [
        "A wrapped line that goes on for quite a while, well past any heading, and only then stops."]
    assert said("?!") == [] and said("") == []


def test_pauses():
    assert T.split("One.[pause 2.5s] Two. [pause] Three.\n\nFour.") == [
        ("say", "One."), ("pause", 2.5), ("say", "Two."), ("pause", None), ("say", "Three."), ("paragraph", None),
        ("say", "Four.")]


def test_phonemes_match_training():
    assert T.phonemes('"Eighteen years," said Lady Arabel.', "en-gb") == \
        "`` ˈeɪtiːn jˈiəz , '' sˈɛd lˈeɪdi ˈaɹəbəl ."
    assert T.ids("a.") == [0, 43, 4]
    assert len(T.VOCAB) == 177 and max(T.VOCAB.values()) == 177


def test_long_sentences_are_cut_at_a_clause():
    long = "The storm came in from the west, and the boats turned back one by one; " * 8
    parts = T.clauses(long.strip(), "en-us")
    assert len(parts) > 1 and all(len(i) <= T.MAX_PHONEMES for _, i in parts)
    assert " ".join(p for p, _ in parts) == long.strip()


@pytest.mark.parametrize("written, spoken", [
    ("Chapter IV", "Chapter four"),
    ("After World War II, King Henry VIII was forgotten.", "After World War two, King Henry the Eighth was forgotten."),
    ("Henry VIII's wives and Elizabeth I.", "Henry the Eighth's wives and Elizabeth the First."),
    ("Apollo XI and Final Fantasy VII", "Apollo eleven and Final Fantasy seven"),
    ("Malcolm X took vitamin C. Charles I think so.", "Malcolm X took vitamin C. Charles I think so."),
    ("a MIX of CV, DC and XL", "a MIX of CV, DC and XL"),
    ("XII", "twelve"),
    ("I saw IV drips after WWII", "I saw IV drips after World War two"),
    ("$5-10 at 9.30 am, 5-10 min", "five to ten dollars at nine thirty A M, five to ten minutes"),
    ("the #1 hit, he is 5'10\"", "the number one hit, he is five foot ten"),
    ("My War Loan, the part I played, Part I: The Sea", "My War Loan, the part I played, Part one: The Sea"),
    ("The Book I read, Type C, CHAPTER XXI.", "The Book I read, Type C, CHAPTER twenty-one."),
    ("on 2026-12-27", "on December twenty-seventh, twenty twenty-six"),
    ("12/27/2026 or 27.12.2026", "December twenty-seventh, twenty twenty-six or December twenty-seventh, twenty twenty-six"),
    ("Call 555-123-4567.", "Call five five five, one two three, four five six seven."),
    ("+1 (555) 123-4567", "one, five five five, one two three, four five six seven"),
    ("Version 2.0.1 at 127.0.0.1", "Version two point zero point one at one hundred and twenty-seven point zero point zero point one"),
    ("1/2 cup, 2 1/2 cups, 3/4 full, 8/10", "a half cup, two and a half cups, three quarters full, eight out of ten"),
    ("½ and 1½", "a half and one and a half"),
    ("6 ft, 100 m, 30 s, 1 kg", "six feet, one hundred meters, thirty seconds, one kilogram"),
    ("a 5 km run in his 30s", "a five kilometer run in his thirties"),
    ("on 30 Jan. 2020, Fig. 3, p. 12", "on the thirtieth of January twenty twenty, figure three, page twelve"),
    ("1914-1918, $1,299.99, 7.5%", "nineteen fourteen to nineteen eighteen, one thousand two hundred and ninety-nine dollars and ninety-nine cents, seven point five percent"),
])
def test_what_strangers_type_first(written, spoken):
    assert T.normalize(written) == spoken


def test_day_or_month_first():
    assert T.normalize("1/2/2026").startswith("January second") and T.normalize("1/2/2026", day_first=True).startswith("February first")


def test_abbreviations_do_not_end_a_sentence():
    assert len(said("On 30 Jan. 2020 it rained. See Fig. 3 on p. 12.")) == 2 and len(said("Gen. Lee and Mt. Fuji.")) == 1
    assert said("1. First item\n2. Second item") == ["one. First item", "two. Second item"]


def test_wrapped_text_is_not_a_list():
    wrapped = "The rain had stopped at last, and Anna walked\ndown to the harbour, where the boats lay\nstill and the wind had gone."
    assert said(wrapped) == [wrapped.replace("\n", " ")]
    assert said("Roses are red\nViolets are blue") == ["Roses are red", "Violets are blue"]


def test_pause_units():
    assert [v for k, v in T.split("[pause 500ms][pause 2 seconds][pause: 1 min][PAUSE]")] == [0.5, 2.0, 60.0, None]
    assert said("He said one word. Pause. Then he left.")[1] == "Pause."
    with pytest.raises(ValueError):
        T.split("[pause 99999999s] hi")


def test_a_missing_full_stop_changes_nothing():
    for t in ("He was already gone", "Two loaves of fresh bread"):
        assert T.clauses(t, "en-gb")[0][1] == T.clauses(t + ".", "en-gb")[0][1]
    assert T.closed('"Is it?"') == '"Is it?"' and T.closed("He said:") == "He said:"


def test_markdown_and_other_scripts():
    md = "# Title\nSee [the docs](https://x.com/a) &amp; `run` it.\n\n```bash\npip install x\n```\n\n- one\n- two\n\n| a | b |\n|---|---|\n| c | d |"
    assert said(T.from_markdown(md)) == ["Title", "See the docs and run it.", "one", "two", "a, b", "c, d"]
    with pytest.raises(ValueError):
        T.split("你好世界，今天天气很好")
    assert said("Café Müller says 你好")
