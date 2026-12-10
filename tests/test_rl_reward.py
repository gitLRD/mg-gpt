from rl.reward import reward, label_topic, repeat_share

OWN_OK = "Check the carburettor float level and the fuel filter, then reset the mixture on both SU carbs. " * 1 + \
         "That usually cures a petrol smell after parking and lumpy running when the engine is warm and idling."


def test_on_topic_clean_reply_scores_positive():
    assert reward("fuel", OWN_OK) == 0.5


def test_leaking_topics_cost_half_each():
    # mentions fuel (own) + cooling + brakes
    txt = OWN_OK + " Also flush the radiator and check the brake pads for wear before the next long trip."
    assert reward("fuel", txt) == 0.5 - 0.5 - 0.5


def test_empty_and_very_short_replies_are_penalised_hard():
    assert reward("fuel", "") == -1.0
    assert reward("fuel", "Check the fuel.") == 0.5 - 1.0   # own topic bonus, but under 10 words


def test_out_of_band_length_penalised():
    long = ("The fuel pump clicks and the petrol flows to the carbs " * 20)
    assert reward("fuel", long) < reward("fuel", OWN_OK)


def test_repetition_penalised():
    rep = "check the fuel line and the petrol filter " * 6
    assert repeat_share(rep) > 0.3
    assert reward("fuel", rep) <= 0.5 - 0.5


def test_no_own_topic_mention_gets_no_bonus():
    txt = "It depends on the car and how it has been looked after, so have a proper look underneath and ask around the club for advice."
    assert reward("fuel", txt) == 0.0


def test_label_topic_uses_strict_list_and_drops_ties_or_blanks():
    assert label_topic("My MGB smells of petrol after parking") == "fuel"
    assert label_topic("What colour should I paint it?") == "body"
    assert label_topic("Hello there") is None
    # strict list: "different" is not gearbox
    assert label_topic("Is it a different car?") is None
