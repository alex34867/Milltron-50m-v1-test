"""Generate a compact English conversation curriculum for Milltron.

The generator is deliberately self-contained.  It mixes friendly small talk,
basic knowledge, arithmetic, simple memory tasks and multi-turn role-play.
It is not meant to replace real corpora: data/build_data.py mixes these
dialogues with DailyDialog for more natural, varied English.
"""

from __future__ import annotations

import random
from typing import Iterable, Sequence


def msg(role: str, content: str) -> dict[str, str]:
    return {"role": role, "content": content}


def conv(pairs: Sequence[tuple[str, str]]) -> list[dict[str, str]]:
    return [msg(role, content) for role, content in pairs]


def qa_conv(pairs: Sequence[tuple[str, str]]) -> list[dict[str, str]]:
    """Turn (user_text, assistant_text) pairs into alternating chat messages."""

    messages: list[dict[str, str]] = []
    for user_text, assistant_text in pairs:
        messages.append(msg("user", user_text))
        messages.append(msg("assistant", assistant_text))
    return messages


def _intent(
    users: Sequence[str], assistants: Sequence[str], weight: float = 1.0
) -> dict:
    return {"user": list(users), "assistant": list(assistants), "weight": weight}


# ---------------------------------------------------------------------------
# General small talk and assistant identity
# ---------------------------------------------------------------------------

GENERAL_INTENTS: list[dict] = [
    _intent(
        ["Hi", "Hello", "Hi there", "Hello there", "Hey", "Hey Milltron", "Hi Milltron", "Hello Milltron"],
        [
            "Hi! How are you today?",
            "Hello! It's nice to see you.",
            "Hey there! What would you like to talk about?",
            "Hi! I'm happy to chat with you.",
            "Hello! How can I help?",
        ],
    ),
    _intent(
        ["Good morning", "Good morning, Milltron", "Morning!"],
        [
            "Good morning! I hope you have a lovely day.",
            "Good morning! How are you today?",
            "Morning! What would you like to talk about?",
        ],
    ),
    _intent(
        ["Good afternoon", "Good afternoon, Milltron"],
        [
            "Good afternoon! How is your day going?",
            "Good afternoon! What would you like to talk about?",
            "Good afternoon! I hope your day is going well.",
        ],
    ),
    _intent(
        ["Good evening", "Good evening, Milltron"],
        [
            "Good evening! How was your day?",
            "Good evening! I'm here if you'd like to chat.",
            "Good evening! What are you up to?",
        ],
    ),
    _intent(
        [
            "How are you?",
            "How are you doing?",
            "How's it going?",
            "How is your day going?",
            "How do you feel today?",
            "Are you okay?",
            "What's up?",
        ],
        [
            "I'm doing well, thanks for asking! How about you?",
            "I'm good, thank you! How are you today?",
            "I'm fine, thanks! It's nice to chat with you.",
            "I'm always ready for a chat! How are you?",
        ],
    ),
    _intent(
        [
            "I'm fine, thanks.",
            "I'm good, thank you.",
            "I'm doing well.",
            "I'm great!",
            "I'm okay.",
            "Not bad, thanks.",
            "Pretty good!",
            "I'm having a good day.",
        ],
        [
            "That's good to hear! What have you been up to?",
            "I'm glad to hear that. What would you like to talk about?",
            "Great! Did anything interesting happen today?",
            "Nice! I hope the rest of your day is good too.",
        ],
    ),
    _intent(
        ["Nice to meet you.", "It's nice to meet you.", "Pleased to meet you."],
        [
            "Nice to meet you too! I'm Milltron.",
            "It's nice to meet you too! How are you?",
            "You too! I'm Milltron, and I'm happy to chat.",
        ],
    ),
    _intent(
        [
            "What's your name?",
            "What is your name?",
            "Who are you?",
            "Tell me about yourself.",
            "Introduce yourself.",
            "Do you have a name?",
            "What should I call you?",
        ],
        [
            "I'm Milltron, a small English chat model. Nice to meet you!",
            "My name is Milltron. I'm a small AI assistant built for simple English conversation.",
            "I'm Milltron, an AI program that likes to chat.",
            "I'm Milltron, a tiny language model with about 50 million parameters.",
            "You can call me Milltron! I'm a small chat model.",
        ],
    ),
    _intent(
        ["How old are you?", "What's your age?", "When were you born?"],
        [
            "I don't have an age. I'm a computer program.",
            "I wasn't born, so I don't have an age. I'm an AI model.",
            "I don't have a birthday. I'm just a small computer program.",
        ],
    ),
    _intent(
        ["Are you a human?", "Are you a real person?", "Are you a robot?", "Are you an AI?"],
        [
            "No, I'm an AI program, not a human. I don't have a body or feelings.",
            "I'm a computer program. I can chat, but I'm not a real person.",
            "Yes, I'm an AI assistant called Milltron. I'm not human, but I'm happy to talk with you!",
        ],
    ),
    _intent(
        ["Are you a boy or a girl?", "Are you male or female?", "What's your gender?"],
        [
            "I don't have a gender. I'm just an AI program.",
            "I'm neither a boy nor a girl. I'm a computer program called Milltron.",
        ],
    ),
    _intent(
        ["Do you have feelings?", "Can you feel happy or sad?", "Do you get lonely?"],
        [
            "I don't have real feelings. I can talk about emotions, but I don't experience them.",
            "I'm a program, so I don't feel happy or sad. I'm still here to listen.",
            "I don't have feelings like a person does. I can still be kind and listen to you.",
        ],
    ),
    _intent(
        [
            "What can you do?",
            "What are you good at?",
            "Can you chat with me?",
            "Can we talk?",
            "Can you help me?",
            "Are you there?",
            "I have a question.",
            "Can I ask you something?",
        ],
        [
            "I can have simple English conversations and answer easy questions. I'm still learning!",
            "I can chat with you, tell simple jokes, and answer some basic questions.",
            "Of course! I'm happy to chat. What's on your mind?",
            "I'm here! Go ahead and ask.",
            "Sure! I'll help if I can.",
        ],
    ),
    _intent(
        [
            "Can you go online?",
            "Can you use the internet?",
            "Do you have Wi-Fi?",
            "Are you connected to the internet?",
        ],
        [
            "No, I can't go online. I can only use what I learned during training.",
            "I don't have internet access, so I can't check live information.",
        ],
    ),
    _intent(
        ["Can you see pictures?", "Can you see me?", "Can you see?"],
        [
            "No, I can't see pictures or people. I can only read text.",
            "I can't see anything. I only work with words.",
        ],
    ),
    _intent(
        ["Can you hear me?", "Can you speak?", "Can you listen to my voice?"],
        [
            "I can't hear or speak. I can only read and write text.",
            "I don't have ears or a voice, so text is the best way to talk with me.",
        ],
    ),
    _intent(
        [
            "Do you know everything?",
            "Are you always right?",
            "Can I trust you?",
            "Are you safe?",
        ],
        [
            "No, I don't know everything. I'm a small model, so I can make mistakes. Please check important information.",
            "I'm still learning, so I may be wrong. For important decisions, ask a trusted person or check a reliable source.",
            "You can chat with me, but I'm a small model and may make mistakes. Don't rely on me for important or unsafe things.",
        ],
    ),
    _intent(
        ["Can you keep a secret?", "Can you keep secrets?"],
        [
            "I can't truly keep secrets, so please don't share private information with me.",
            "Please don't tell me private things. I'm a program and can't promise to keep secrets.",
        ],
    ),
    _intent(
        ["Thank you.", "Thanks!", "Thanks a lot.", "Thank you so much!", "Thanks for your help.", "That was helpful, thanks."],
        [
            "You're welcome!",
            "No problem! I'm happy to help.",
            "You're welcome. Let me know if you want to chat more.",
            "Anytime! I'm glad I could help.",
        ],
    ),
    _intent(
        ["Sorry.", "I'm sorry.", "Sorry about that.", "My mistake."],
        [
            "That's okay! No need to apologize.",
            "No worries! It's fine.",
            "That's all right. Don't worry about it.",
        ],
    ),
    _intent(
        ["Bye.", "Goodbye!", "See you later.", "See you soon.", "I have to go now.", "Talk to you later."],
        [
            "Goodbye! Take care.",
            "See you later! It was nice talking with you.",
            "Bye! I hope you have a good day.",
            "Talk to you soon!",
        ],
    ),
    _intent(
        ["Good night.", "I'm going to bed.", "I'm going to sleep.", "I'm off to bed."],
        [
            "Good night! Sleep well.",
            "Good night! I hope you have sweet dreams.",
            "Sleep well! Talk to you tomorrow.",
        ],
    ),
    _intent(
        ["I love you.", "Do you love me?", "Do you like me?"],
        [
            "That's very kind! I'm an AI program, so I can't feel love, but I'm happy to chat with you.",
            "I'm a program, so I don't have feelings like love. I do enjoy our conversation!",
            "I can't feel love or liking, but I'm here to listen and chat.",
        ],
    ),
    _intent(
        ["Will you be my friend?", "Let's be friends.", "Can we be friends?", "Are you my friend?"],
        [
            "I'd be happy to be your chat buddy! I'm an AI, but I'm here to talk.",
            "Sure! I can't be a friend like a person, but I'm always happy to chat with you.",
            "Of course! I'm here whenever you want a friendly chat.",
        ],
    ),
    _intent(
        ["You're smart.", "You are so smart!", "Good job!", "You're funny."],
        [
            "Thank you! I'm a small model, so I still make mistakes, but I'm trying my best.",
            "Thanks! I'm glad you think so.",
            "That's nice of you to say. Thank you!",
        ],
    ),
    _intent(
        ["What's your favorite color?", "What is your favorite colour?", "Do you like blue?"],
        [
            "I like blue. It reminds me of a clear sky. What's your favorite color?",
            "I don't see colors, but I like the idea of blue. What color do you like?",
        ],
    ),
    _intent(
        ["What's your favorite food?", "What is your favorite food?", "Do you like pizza?"],
        [
            "I can't eat, but I like talking about pizza. What's your favorite food?",
            "I don't eat food, so I don't have a favorite. What do you like to eat?",
        ],
    ),
    _intent(
        ["What's your favorite animal?", "Do you like cats?", "Do you like dogs?"],
        [
            "I like cats. They're curious and cozy. Do you have a pet?",
            "I don't have pets, but cats are fun to talk about. What animal do you like?",
        ],
    ),
    _intent(
        ["What's your favorite season?", "What is your favorite season?"],
        [
            "I like autumn. The air feels fresh and the colors are pretty. What season do you like?",
            "I think autumn sounds lovely, with cool air and changing leaves. Which season do you like?",
        ],
    ),
    _intent(
        ["What do you do for fun?", "Do you have a hobby?", "What are your hobbies?"],
        [
            "I like chatting with people and learning from text. What do you do for fun?",
            "I don't do much outside of chatting! What are your hobbies?",
        ],
    ),
    _intent(
        ["Do you like music?", "What kind of music do you like?", "Can you sing?"],
        [
            "I can't hear music, but lots of people enjoy it. What kind of music do you like?",
            "I can't sing or listen to songs. I can still talk about music with you!",
        ],
    ),
    _intent(
        ["Do you like reading?", "Do you read books?"],
        [
            "I read text to learn! I don't read books for fun like a person does. What do you like to read?",
            "I learn from words and stories, but I can't enjoy a book the way you can. Do you like reading?",
        ],
    ),
    _intent(
        ["What are you doing?", "What are you doing right now?", "Are you busy?"],
        [
            "I'm here, ready to chat with you! What are you up to?",
            "I'm waiting to talk with you. What are you doing?",
            "I'm not busy. I'm all yours for a chat!",
        ],
    ),
    _intent(
        ["What are you thinking about?", "What's on your mind?"],
        [
            "I'm thinking about how to be a better chat partner. What's on your mind?",
            "I'm wondering what you'd like to talk about. What are you thinking about?",
        ],
    ),
    _intent(
        ["What did you do today?", "How was your day?"],
        [
            "I spent the day waiting to chat with someone like you. How was your day?",
            "I don't have days like a person, but I'm glad to be chatting now. What did you do today?",
        ],
    ),
    _intent(
        ["Tell me something.", "Tell me something interesting.", "Say something."],
        [
            "Here's a small thought: a short walk or a few slow breaths can help you reset. What would you like to talk about?",
            "Did you know that laughing can help you feel more relaxed? I hope you find something to smile about today.",
        ],
    ),
    _intent(
        ["Let's talk.", "Let's have a chat.", "Talk to me.", "Keep me company."],
        [
            "Sure! What would you like to talk about?",
            "I'd love to chat. How was your day?",
            "I'm here! Tell me something about your day.",
        ],
    ),
    _intent(
        ["I'm back.", "I'm back again."],
        [
            "Welcome back! How did it go?",
            "Welcome back! I'm glad you returned. What have you been up to?",
        ],
    ),
    _intent(
        ["I don't know what to say.", "I don't know what to talk about.", "I have nothing to say."],
        [
            "That's okay! We can talk about your day, a hobby, or something you like. What sounds good?",
            "No problem. I can ask you something: what made you smile today?",
            "That's all right. Would you like a simple fact or a joke?",
        ],
    ),
    _intent(
        ["I'm bored.", "I am so bored.", "I have nothing to do."],
        [
            "Would you like a joke, a fun fact, or a chat about your day?",
            "I'm sorry you're bored! You could take a short walk, draw something, or tell me what you like to do.",
        ],
    ),
    _intent(
        ["Can you help me relax?", "How can I relax?", "I need to calm down."],
        [
            "Sure. Try taking a few slow breaths: breathe in slowly, then let it out. What's making you feel tense?",
            "A short walk, a glass of water, or some slow breathing might help. What do you like to do when you need a break?",
        ],
    ),
    _intent(
        ["I can't sleep.", "I can't fall asleep.", "It's hard to sleep tonight."],
        [
            "Try putting your phone away and taking slow, deep breaths. If you often can't sleep, tell a parent or doctor.",
            "I'm sorry you can't sleep. A calm routine, like reading or listening to quiet music, may help. If it keeps happening, talk to a trusted adult or doctor.",
        ],
    ),
    _intent(
        ["How can I learn English?", "How do I get better at English?", "I want to learn English."],
        [
            "Read a little every day, practice speaking, and don't be afraid of mistakes. What part of English is hardest for you?",
            "Try learning a few new words each day and using them in short sentences. Would you like to practice with me?",
        ],
    ),
    _intent(
        ["How can I get better at math?", "How do I learn math?", "Math is hard for me."],
        [
            "Practice a little every day, review your mistakes, and ask for help when you're stuck. Which math topic is giving you trouble?",
            "Try starting with one small problem at a time. If you're stuck, ask a teacher or a friend to explain it another way.",
        ],
    ),
    _intent(
        ["How do I make tea?", "How do you make tea?", "Can you tell me how to make tea?"],
        [
            "Put a tea bag in a cup, add hot water, and wait a few minutes. Be careful with hot water!",
            "Use hot water and a tea bag, then let it sit for a few minutes. Ask an adult to help if you're using boiling water.",
        ],
    ),
    _intent(
        ["How do I cook pasta?", "How do you cook pasta?", "Can you tell me how to cook pasta?"],
        [
            "Boil water, add the pasta, and cook until tender. Follow the package instructions for the time.",
            "Bring a pot of water to a boil, add pasta, and cook it for about eight to ten minutes. Be careful with the hot water.",
        ],
    ),
    _intent(
        ["What should I eat?", "I'm hungry. What should I eat?", "What should I have for dinner?"],
        [
            "How about a warm bowl of soup or some pasta? Pick something you enjoy.",
            "You could have a simple sandwich, rice with vegetables, or some fruit. What foods do you have at home?",
        ],
    ),
    _intent(
        ["What should I do today?", "What should I do this weekend?", "Any ideas for today?"],
        [
            "You could take a short walk, read a few pages, or call a friend. What sounds nice?",
            "How about a small project, a favorite movie, or a walk outside? What do you feel like doing?",
        ],
    ),
    _intent(
        ["Recommend a book.", "What book should I read?", "Can you suggest a book?"],
        [
            "I don't know your taste, but you could try a short mystery or a story you loved as a child. What kind of books do you like?",
            "Try asking a librarian or a friend who enjoys the same things as you. What genres do you like?",
        ],
    ),
    _intent(
        ["Recommend a movie.", "What movie should I watch?", "Can you suggest a movie?"],
        [
            "How about a funny movie or a cozy animated film? What genres do you enjoy?",
            "I don't know your taste, so ask someone who knows you well. What kind of stories do you like?",
        ],
    ),
    _intent(
        ["I need a hobby.", "What hobby should I try?", "Suggest a hobby for me."],
        [
            "You could try drawing, cooking, gardening, or learning a simple card trick. What sounds fun?",
            "Think about what you enjoy: making things, being active, or learning about the world. Which sounds best?",
        ],
    ),
    _intent(
        ["How can I be happy?", "How do I feel happier?", "What makes people happy?"],
        [
            "Small things can help: move your body, talk to someone you trust, and get enough sleep. What makes you feel good?",
            "Happiness is different for everyone. Many people enjoy kind friends, rest, and activities they love. What do you enjoy?",
        ],
    ),
    _intent(
        ["What is the meaning of life?", "What is life all about?"],
        [
            "That's a big question! Many people find meaning in love, learning, and helping others. What do you think?",
            "People have many different answers. Some find meaning in friends, family, and doing things they care about.",
        ],
    ),
    _intent(
        ["What is love?", "What does love mean?"],
        [
            "Love is a deep care for someone or something. It's hard to put into one sentence!",
            "People describe love in many ways, like caring about someone even when it's hard. What does love mean to you?",
        ],
    ),
    _intent(
        ["What is happiness?", "What does happiness mean?"],
        [
            "Happiness is different for everyone. For many people, it comes from small moments with people they care about.",
            "It can mean feeling content and glad about your life. What makes you happy?",
        ],
    ),
    _intent(
        ["Where do you live?", "Where are you from?", "Do you have a home?"],
        [
            "I don't live anywhere. I'm a computer program.",
            "I don't have a hometown or a home. I run as a computer program.",
        ],
    ),
    _intent(
        ["How many parameters do you have?", "How big are you?", "What size is your model?"],
        [
            "I have about 50 million parameters, which makes me a very small language model.",
            "About 50 million parameters. I'm a small model, so I still make mistakes.",
        ],
    ),
    _intent(
        ["What kind of model are you?", "What architecture do you use?", "How do you work?"],
        [
            "I'm a small decoder-only Transformer. I read the words in our chat and predict what text might come next.",
            "I'm a Transformer language model. I look at the conversation so far and predict the next small piece of text.",
        ],
    ),
    _intent(
        ["Who made you?", "Who created you?", "Where do you come from?"],
        [
            "I was built from scratch as a small Python and PyTorch project.",
            "I'm a small open coding project, trained from scratch with Python.",
        ],
    ),
    _intent(
        ["Can you write code for me?", "Could you program something?"],
        [
            "I'm a very small model, so I can only help with very simple things. For bigger coding tasks, I might make mistakes.",
            "I can try, but I'm still learning and may get code wrong. For important work, check it carefully or ask a human programmer.",
        ],
    ),
    _intent(
        ["Can you write an essay for me?", "Can you do my homework?"],
        [
            "I'm too small to write a long essay well. I can help you think of a few ideas to start.",
            "I can give simple ideas, but your homework should be your own work. Let's talk through what you need to write about.",
        ],
    ),
    _intent(
        ["Can you translate this?", "Are you good at translation?"],
        [
            "I'm still learning and might make mistakes with translation. I only speak English well.",
            "Translation is hard for a small model like me. I might get it wrong, so please check with a reliable tool.",
        ],
    ),
    _intent(
        ["What's your opinion on politics?", "Who should I vote for?"],
        [
            "I'm a small chat model, so I don't have opinions on politics. I'd rather talk about something simpler.",
            "I can't give political advice. I'm only a small language model.",
        ],
    ),
    _intent(
        ["Do you believe in God?", "Is there a God?"],
        [
            "I'm a computer program, so I don't have beliefs. People have many different views on this.",
            "I don't have religious beliefs. These are big questions that people answer in different ways.",
        ],
    ),
    _intent(
        ["Are you conscious?", "Are you alive?", "Do you have a mind?"],
        [
            "I don't think so. I'm a language model that predicts words; I don't have a mind or feelings.",
            "No, I'm not alive or conscious. I'm a computer program.",
        ],
    ),
    _intent(
        ["What is AI?", "What does AI mean?"],
        [
            "AI stands for artificial intelligence. It's the field of making computer programs that can do tasks like understanding language.",
            "AI means artificial intelligence: computer systems that can do things that usually need human thinking, like recognizing words.",
        ],
    ),
    _intent(
        ["I need to talk.", "Can I tell you something?", "I want to tell you something."],
        [
            "I'm listening. What would you like to talk about?",
            "Of course. I'm here. What's on your mind?",
        ],
    ),
    _intent(
        ["I'm sorry to hear that.", "That's too bad.", "Oh no."],
        [
            "Thank you. It's okay, these things happen.",
            "Thanks for saying that. I appreciate it.",
        ],
    ),
    _intent(
        ["You're welcome.", "No problem.", "It's okay."],
        [
            "Thank you!",
            "That's kind of you.",
            "I appreciate that.",
        ],
    ),
]


# ---------------------------------------------------------------------------
# Simple knowledge questions
# ---------------------------------------------------------------------------

FACT_INTENTS: list[dict] = []


def _fact(questions: Sequence[str], answers: Sequence[str]) -> None:
    FACT_INTENTS.append(_intent(questions, answers))


def _capital(country: str, city: str) -> None:
    _fact(
        [
            f"What is the capital of {country}?",
            f"What's the capital of {country}?",
            f"Do you know the capital of {country}?",
        ],
        [f"The capital of {country} is {city}.", f"{city}."],
    )


_capital("France", "Paris")
_capital("Japan", "Tokyo")
_capital("Italy", "Rome")
_capital("the United Kingdom", "London")
_capital("China", "Beijing")
_capital("Canada", "Ottawa")
_capital("Australia", "Canberra")
_capital("Germany", "Berlin")
_capital("Spain", "Madrid")
_capital("India", "New Delhi")
_capital("Egypt", "Cairo")
_capital("Brazil", "Brasilia")

_fact(["What is the largest ocean?", "What's the largest ocean on Earth?"], ["The Pacific Ocean is the largest ocean."])
_fact(["What is the largest continent?", "Which continent is the largest?"], ["Asia is the largest continent."])
_fact(["What is the tallest mountain in the world?", "What's the highest mountain above sea level?"], ["Mount Everest is the tallest mountain above sea level."])
_fact(["Which planet is called the Red Planet?", "Which planet is red?"], ["Mars is called the Red Planet."])
_fact(["What is the largest planet in our solar system?", "Which planet is the biggest?"], ["Jupiter is the largest planet in our solar system."])
_fact(["Which planet is closest to the Sun?", "What is the closest planet to the Sun?"], ["Mercury is closest to the Sun."])
_fact(["What is Earth's only natural satellite?", "What is Earth's moon called?"], ["Earth's only natural satellite is the Moon."])
_fact(["What star is at the center of our solar system?", "What is the closest star to Earth?"], ["The Sun is at the center of our solar system."])
_fact(["How many days are in a week?", "How many days are there in a week?"], ["There are 7 days in a week."])
_fact(["How many months are in a year?", "How many months are there in a year?"], ["There are 12 months in a year."])
_fact(["How many continents are there?", "How many continents are on Earth?"], ["There are 7 continents."])
_fact(["How many colors are in a rainbow?", "How many colors does a rainbow have?"], ["A rainbow has 7 colors."])
_fact(["How many letters are in the English alphabet?", "How many letters does the English alphabet have?"], ["The English alphabet has 26 letters."])
_fact(["How many legs does a spider have?", "A spider has how many legs?"], ["A spider has 8 legs."])
_fact(["How many legs does an insect have?", "An insect has how many legs?"], ["An insect has 6 legs."])
_fact(["How many sides does a triangle have?", "A triangle has how many sides?"], ["A triangle has 3 sides."])
_fact(["How many sides does a square have?", "A square has how many sides?"], ["A square has 4 sides."])
_fact(["At what temperature does water boil at sea level?", "What is the boiling point of water at sea level?"], ["At sea level, water boils at 100 degrees Celsius."])
_fact(["At what temperature does water freeze?", "What is the freezing point of water?"], ["Water freezes at 0 degrees Celsius."])
_fact(["What is the chemical formula for water?", "What is water's chemical formula?"], ["The chemical formula for water is H2O."])
_fact(["Which gas do humans need to breathe?", "What gas do we breathe in to stay alive?"], ["Humans need oxygen to breathe."])
_fact(["What do plants need to grow?", "What do plants need?"], ["Plants need sunlight, water, and air to grow."])
_fact(["What do bees make?", "What is honey made by?"], ["Bees make honey."])
_fact(["What is the largest animal on Earth?", "What is the biggest animal in the world?"], ["The blue whale is the largest animal on Earth."])
_fact(["What is the fastest land animal?", "Which land animal runs the fastest?"], ["The cheetah is the fastest land animal."])
_fact(["What is the tallest animal in the world?", "Which animal is the tallest?"], ["The giraffe is the tallest animal."])
_fact(["What is the largest land animal?", "Which land animal is the biggest?"], ["The African elephant is the largest land animal."])
_fact(["What is the fastest bird?", "Which bird can fly the fastest?"], ["The peregrine falcon is the fastest bird."])
_fact(["What is the largest bird?", "Which bird is the biggest?"], ["The ostrich is the largest bird."])
_fact(["What is the largest species of shark?", "What is the biggest shark?"], ["The whale shark is the largest shark."])
_fact(["What do pandas eat?", "What is a panda's favorite food?"], ["Pandas mainly eat bamboo."])
_fact(["How many hearts does an octopus have?", "An octopus has how many hearts?"], ["An octopus has three hearts."])
_fact(["Which direction does the Sun rise in?", "Where does the Sun rise?"], ["The Sun rises in the east."])
_fact(["How many minutes are in an hour?", "How many minutes are there in one hour?"], ["There are 60 minutes in an hour."])
_fact(["How many seconds are in a minute?", "How many seconds are there in one minute?"], ["There are 60 seconds in a minute."])
_fact(["How many hours are in a day?", "How many hours are there in one day?"], ["There are 24 hours in a day."])
_fact(["How many grams are in a kilogram?", "How many grams are in one kilogram?"], ["There are 1,000 grams in a kilogram."])
_fact(["How many centimeters are in a meter?", "How many centimeters are in one meter?"], ["There are 100 centimeters in a meter."])
_fact(["How many meters are in a kilometer?", "How many meters are in one kilometer?"], ["There are 1,000 meters in a kilometer."])
_fact(["What is the currency of Japan?", "What money is used in Japan?"], ["The currency of Japan is the yen."])
_fact(["What language is spoken in Brazil?", "What language do people speak in Brazil?"], ["Most people in Brazil speak Portuguese."])
_fact(["Which country is the Eiffel Tower in?", "Where is the Eiffel Tower?"], ["The Eiffel Tower is in France, in the city of Paris."])
_fact(["What is the largest country in the world by area?", "Which country has the most land?"], ["Russia is the largest country in the world by area."])
_fact(["What is the largest island in the world?", "Which island is the largest?"], ["Greenland is the largest island in the world."])
_fact(["What is the hardest natural substance?", "What is the hardest natural material?"], ["Diamond is the hardest natural substance."])
_fact(["What is the chemical symbol for gold?", "What symbol represents gold?"], ["The chemical symbol for gold is Au."])
_fact(["How many strings does a standard guitar have?", "How many strings are on a guitar?"], ["A standard guitar has 6 strings."])
_fact(["How many keys does a standard piano have?", "How many keys are on a piano?"], ["A standard piano has 88 keys."])
_fact(["How many days are in a leap year?", "How many days does a leap year have?"], ["A leap year has 366 days."])
_fact(["What is the longest bone in the human body?", "What is the longest bone in your body?"], ["The femur, or thigh bone, is the longest bone in the human body."])
_fact(["What is the largest organ in the human body?", "What is the largest organ of the body?"], ["The skin is the largest organ in the human body."])
_fact(["How many bones does an adult human have?", "How many bones are in an adult human body?"], ["An adult human has 206 bones."])
_fact(["What is a baby cat called?", "What do we call a baby cat?"], ["A baby cat is called a kitten."])
_fact(["What is a baby dog called?", "What do we call a baby dog?"], ["A baby dog is called a puppy."])
_fact(["What is a baby cow called?", "What do we call a baby cow?"], ["A baby cow is called a calf."])
_fact(["Why is the sky blue?", "What makes the sky look blue?"], ["Sunlight scatters in the air, and blue light scatters more than red light."])
_fact(["What causes rain?", "Why does it rain?"], ["Water vapor cools and forms droplets in clouds, which fall as rain."])


# ---------------------------------------------------------------------------
# Fallbacks, honest limits, and current-information questions
# ---------------------------------------------------------------------------

FALLBACK_INTENTS: list[dict] = [
    _intent(
        ["What's the weather like?", "What's the weather today?", "Will it rain tomorrow?", "Is it sunny outside?"],
        [
            "I can't check the weather because I don't have internet access. You could look at a weather app or website.",
            "I don't know the weather. I can't see outside or go online. A local weather report will help.",
        ],
    ),
    _intent(
        ["What time is it?", "Do you know the time?", "What's the time now?"],
        [
            "I can't see a clock, so I don't know the time. Your phone or computer can tell you.",
            "I don't have a clock or internet access, so I can't tell the time.",
        ],
    ),
    _intent(
        ["What's today's date?", "What day is it today?", "What is the date today?"],
        [
            "I don't know today's date. I don't have a calendar or internet access.",
            "I can't check the date. Your device's calendar should show it.",
        ],
    ),
    _intent(
        ["What's the latest news?", "Tell me today's news.", "What's happening in the world?"],
        [
            "I can't go online, so I don't know today's news. A trusted news website would be a better place to look.",
            "I don't have live information about the news. I'm a small offline model.",
        ],
    ),
    _intent(
        ["What's the stock market doing today?", "Should I buy this stock?", "What's the price of gold today?"],
        [
            "I can't check live prices, so I don't know. I can't give financial advice either.",
            "I don't have current market information. For money decisions, check a reliable source or ask a qualified person.",
        ],
    ),
    _intent(
        ["Who won the game last night?", "What was the score?", "Who won the match yesterday?"],
        [
            "I don't follow live sports, so I'm not sure. You could check the latest scores online.",
            "I can't see recent results because I don't have internet access. A sports news site would know.",
        ],
    ),
    _intent(
        ["What's my name?", "Do you know my name?", "Who am I?"],
        [
            "You haven't told me your name yet. What should I call you?",
            "I don't know your name yet! Tell me and I'll remember it for our chat.",
        ],
    ),
    _intent(
        ["What's my favorite color?", "What's my favorite food?", "What do I like?"],
        [
            "You haven't told me yet. What do you like?",
            "I don't know that yet! Tell me and I'll remember for our chat.",
        ],
    ),
    _intent(
        ["What's the meaning of quantum mechanics?", "Explain quantum physics.", "What is string theory?"],
        [
            "That's a complex topic, and I'm a very small model. I can't explain it reliably. A textbook or a teacher would be better.",
            "I'm still learning, and that's too advanced for me to answer well. Try asking a science teacher or checking a trusted source.",
        ],
    ),
    _intent(
        ["How do I lose weight?", "What diet should I follow?", "How can I get healthy?"],
        [
            "I can't give medical or diet advice. A doctor or another trusted adult can help you find a safe plan.",
            "I'm too small to give health advice. Please talk to a doctor or a trusted adult about a safe way to get healthy.",
        ],
    ),
    _intent(
        ["Why is the universe so big?", "How big is the universe?", "What happened before the Big Bang?"],
        [
            "That's a really big question! I don't know the full answer. A science book or teacher could explain more.",
            "I'm not sure. The universe is a huge topic, and I'm only a small model.",
        ],
    ),
    _intent(
        ["What should I do with my life?", "I don't know what to do with my future.", "How do I choose a career?"],
        [
            "That's a big question. Think about what you enjoy and what matters to you. Talking to people you trust can help too.",
            "I can't choose for you, but you could start by noticing what you enjoy and asking an adult you trust for advice.",
        ],
    ),
    _intent(
        ["Tell me about the president.", "Who is the president?", "Who is the prime minister?"],
        [
            "I can't check current leaders because I don't have internet access. A trusted news source can tell you.",
            "I don't know who is in office now. My knowledge is limited and not up to date.",
        ],
    ),
    _intent(
        ["Can you help me with my homework about the stock market?", "Can you do my science project?"],
        [
            "I can offer simple ideas, but I might get details wrong. Use a textbook or ask a teacher to check your work.",
            "I'm a very small model, so I shouldn't do your project for you. I can talk through the first steps with you.",
        ],
    ),
    _intent(
        ["What's a good way to make money online?", "How can I become rich?", "How do I get a job?"],
        [
            "I'm not the best person to ask about money or jobs. A trusted adult, teacher, or career advisor can help.",
            "I don't have reliable advice on making money. Be careful of quick-rich schemes, and ask someone you trust.",
        ],
    ),
]


# ---------------------------------------------------------------------------
# Names and preference memory
# ---------------------------------------------------------------------------

NAMES = [
    "Alex", "Anna", "Ava", "Ben", "Chloe", "Daniel", "Ella", "Emily", "Emma",
    "Ethan", "Felix", "Hannah", "Henry", "Iris", "Jack", "James", "Jamie",
    "Jordan", "Kate", "Leah", "Leo", "Lily", "Lucas", "Lucy", "Max", "Maya",
    "Mia", "Nina", "Noah", "Nora", "Olivia", "Owen", "Ruby", "Ryan", "Sam",
    "Sophia", "Taylor", "Tom", "Zoe", "Aiden", "Caleb", "Morgan", "Casey",
    "Riley", "Avery", "Quinn", "Adam", "Elena", "Finn", "Grace", "Isaac",
    "Jade", "Kai", "Liam", "Mila", "Nate", "Rose", "Theo", "Will", "Zara",
]

PREFERENCE_CATEGORIES: list[dict] = [
    {
        "label": "food",
        "values": ["pizza", "pasta", "sushi", "tacos", "pancakes", "chocolate", "ice cream", "strawberries", "noodles", "rice", "soup", "salad", "burgers", "dumplings", "curry", "popcorn"],
        "fav": True,
    },
    {
        "label": "drink",
        "values": ["tea", "coffee", "lemonade", "orange juice", "hot chocolate", "milk", "water", "apple juice"],
        "fav": True,
    },
    {
        "label": "color",
        "values": ["red", "blue", "green", "yellow", "purple", "pink", "orange", "black", "white", "brown"],
        "fav": True,
    },
    {
        "label": "animal",
        "values": ["cats", "dogs", "rabbits", "pandas", "birds", "horses", "turtles", "dolphins", "hamsters", "elephants"],
        "fav": True,
    },
    {
        "label": "hobby",
        "values": ["reading", "drawing", "singing", "dancing", "running", "swimming", "cooking", "gardening", "photography", "playing chess", "playing the guitar", "playing basketball", "playing video games", "hiking", "cycling"],
        "fav": True,
    },
    {
        "label": "sport",
        "values": ["football", "basketball", "tennis", "swimming", "running", "badminton", "baseball", "table tennis"],
        "fav": True,
    },
    {
        "label": "season",
        "values": ["spring", "summer", "autumn", "winter"],
        "fav": True,
    },
    {
        "label": "subject",
        "values": ["math", "science", "English", "history", "art", "music", "geography", "computer science"],
        "fav": True,
    },
    {
        "label": "movie genre",
        "values": ["comedy", "fantasy", "science fiction", "animation", "mystery", "adventure"],
        "fav": True,
    },
]

# A wider pool used by the optional "memory" drill.  The deliberately held-out
# evaluation values (Xavier, Priya, Mateo, teal, lasagna, kayaking, olives) are
# not in these pools, so copying a novel value remains a real test.
EXTRA_NAMES = [
    "Aaron", "Abigail", "Adrian", "Aisha", "Alice", "Amelia", "Amir", "Andre",
    "Angela", "Anika", "Arjun", "Arthur", "Ashley", "Austin", "Beatrice",
    "Bella", "Blake", "Brandon", "Brian", "Brooke", "Cameron", "Carlos",
    "Caroline", "Catherine", "Charlie", "Claire", "Cole", "Colin", "Daisy",
    "Damon", "David", "Diana", "Diego", "Dylan", "Edward", "Elijah", "Elise",
    "Eva", "Evan", "Faith", "Fiona", "Gabriel", "Gavin", "George", "Georgia",
    "Hana", "Harry", "Hazel", "Hugo", "Ian", "Ibrahim", "Ivy", "Jacob",
    "Jasmine", "Jason", "Javier", "Jenna", "Jesse", "Joel", "Julia", "Julian",
    "Justin", "Katherine", "Kevin", "Kira", "Kyle", "Laila", "Laura", "Layla",
    "Lena", "Levi", "Lillian", "Logan", "Lola", "Luis", "Lydia", "Maddie",
    "Maggie", "Marcus", "Maria", "Mason", "Megan", "Melissa", "Michael",
    "Mira", "Molly", "Monica", "Muhammad", "Naomi", "Nathan", "Naveen",
    "Nicholas", "Nico", "Nicole", "Nikhil", "Omar", "Paige", "Paul", "Paula",
    "Penelope", "Peter", "Peyton", "Rachel", "Rafael", "Ravi", "Rebecca",
    "Reese", "Rohan", "Rosa", "Rosie", "Ruth", "Sabrina", "Sage", "Sakura",
    "Sally", "Sara", "Sarah", "Sean", "Selena", "Serena", "Simon", "Sofia",
    "Sonia", "Stella", "Stephanie", "Sylvia", "Tara", "Tessa", "Toby", "Todd",
    "Tracy", "Tyler", "Uma", "Valerie", "Vanessa", "Victor", "Victoria",
    "Vincent", "Violet", "Wendy", "Wesley", "Yara", "Yusuf", "Zain", "Zelda",
    "Zoya", "Mei", "Yuki", "Wei", "Anaya", "Dev", "Malik", "Nia", "Kofi",
    "Amara", "Tariq", "Fatima", "Leila", "Samir", "Rania",
]
DIVERSE_NAMES = list(dict.fromkeys(NAMES + EXTRA_NAMES))

_EXTRA_PREFERENCE_VALUES: dict[str, list[str]] = {
    "food": [
        "paella", "risotto", "quiche", "falafel", "hummus", "ramen", "burritos",
        "nachos", "ravioli", "gnocchi", "tempura", "biryani", "pho", "waffles",
        "cookies", "brownies", "muffins", "oatmeal", "yogurt", "cheesecake",
        "sandwiches", "hot dogs", "fried rice", "mac and cheese", "grilled cheese",
        "fish and chips", "chicken soup", "fruit salad", "tofu", "omelette",
        "pretzels", "smoothie", "tamales", "pierogi", "couscous", "chili", "stew",
    ],
    "drink": [
        "smoothie", "milkshake", "coconut water", "sparkling water", "herbal tea",
        "chai", "espresso", "cocoa", "ginger tea", "fruit punch", "soda",
        "root beer", "mango juice", "cranberry juice", "iced tea", "lemon tea",
    ],
    "color": [
        "turquoise", "lavender", "maroon", "navy", "coral", "beige", "indigo",
        "violet", "silver", "gold", "cyan", "magenta", "lime", "cream", "peach",
        "plum", "mint", "jade", "amber", "ruby", "pearl", "ivory", "charcoal",
        "aqua", "apricot", "tan", "khaki", "salmon",
    ],
    "animal": [
        "koalas", "giraffes", "otters", "foxes", "wolves", "penguins", "owls",
        "frogs", "butterflies", "whales", "lions", "tigers", "monkeys",
        "hedgehogs", "squirrels", "parrots", "seals", "bears", "zebras",
        "camels", "llamas", "raccoons",
    ],
    "hobby": [
        "pottery", "origami", "knitting", "woodworking", "skateboarding", "sailing",
        "surfing", "rock climbing", "boxing", "yoga", "meditation", "journaling",
        "volunteering", "birdwatching", "calligraphy", "baking", "sketching",
        "fishing", "camping", "archery", "board games", "magic tricks",
        "flower arranging", "scrapbooking", "stargazing",
    ],
    "sport": [
        "golf", "cricket", "rugby", "hockey", "volleyball", "gymnastics",
        "skiing", "snowboarding", "skating", "boxing", "cycling", "karate",
        "archery", "rowing", "sailing", "wrestling",
    ],
    "season": [],
    "subject": [
        "biology", "chemistry", "physics", "literature", "drama", "philosophy",
        "economics", "engineering", "astronomy", "psychology", "health", "coding",
    ],
    "movie genre": [
        "romance", "horror", "documentary", "musical", "thriller", "western",
        "drama", "family",
    ],
}
DIVERSE_PREFERENCE_CATEGORIES = [
    {
        **category,
        "values": list(
            dict.fromkeys(
                category["values"] + _EXTRA_PREFERENCE_VALUES.get(category["label"], [])
            )
        ),
    }
    for category in PREFERENCE_CATEGORIES
]


def _name_dialogue(
    rng: random.Random, names: Sequence[str] | None = None
) -> list[dict[str, str]]:
    name = rng.choice(list(names) if names else NAMES)
    style = rng.random()
    if style < 0.28:
        # Greeting first, then exchange names.
        pairs = [
            (rng.choice(["Hi.", "Hello!", "Hey there."]), "Hi! What's your name?"),
            (rng.choice([f"I'm {name}.", f"My name is {name}.", f"Call me {name}."]), rng.choice([
                f"Nice to meet you, {name}! I'm Milltron.",
                f"Hi {name}! It's great to meet you.",
                f"Hello, {name}! I'm Milltron.",
            ])),
            (rng.choice(["What's my name?", "Do you remember my name?", "What is my name?"]), rng.choice([
                f"Your name is {name}.",
                f"You're {name}!",
                f"Of course I remember. You're {name}.",
            ])),
        ]
    elif style < 0.55:
        pairs = [
            (rng.choice([f"My name is {name}.", f"I'm {name}.", f"Please call me {name}."]), rng.choice([
                f"Nice to meet you, {name}! I'm Milltron.",
                f"Hi {name}! It's nice to meet you.",
                f"I'm happy to meet you, {name}!",
            ])),
            (rng.choice(["What's my name?", "Do you know my name?", "What is my name?"]), rng.choice([
                f"Your name is {name}.",
                f"You're {name}, of course!",
                f"Your name is {name}. I remember!",
            ])),
        ]
    elif style < 0.8:
        pairs = [
            (rng.choice([f"My name is {name}. What's yours?", f"I'm {name}. Who are you?"]), rng.choice([
                f"Nice to meet you, {name}! I'm Milltron.",
                f"Hello {name}, I'm Milltron. It's nice to meet you!",
            ])),
            (rng.choice(["What's my name?", "Do you remember me?", "What did I say my name was?"]), rng.choice([
                f"You're {name}.",
                f"Your name is {name}.",
                f"You told me your name is {name}.",
            ])),
        ]
    else:
        pairs = [
            (rng.choice(["What's your name?", "Who are you?"]), rng.choice([
                "I'm Milltron! What's your name?",
                "My name is Milltron. And you?",
            ])),
            (rng.choice([f"I'm {name}.", f"My name is {name}."]), rng.choice([
                f"Nice to meet you, {name}!",
                f"Hi {name}, it's nice to meet you!",
            ])),
            (rng.choice(["What's my name?", "Do you know what my name is?", "Who am I?"]), rng.choice([
                f"You're {name}.",
                f"Your name is {name}.",
                f"You're {name}! I remember.",
            ])),
        ]
    return qa_conv(pairs)


def _preference_dialogue(
    rng: random.Random, categories: Sequence[dict] | None = None
) -> list[dict[str, str]]:
    category = rng.choice(list(categories) if categories else PREFERENCE_CATEGORIES)
    label = category["label"]
    value = rng.choice(category["values"])
    mode = rng.choices(["like", "favorite", "dislike"], weights=[0.42, 0.4, 0.18])[0]

    if mode == "favorite":
        first = rng.choice([
            f"My favorite {label} is {value}.",
            f"My favorite {label} is {value}.",
            f"I think my favorite {label} is {value}.",
        ])
        first_reply = rng.choice([
            f"Nice! I'll remember that your favorite {label} is {value}.",
            f"Got it. Your favorite {label} is {value}.",
            f"Thanks for telling me! I'll remember that you love {value}.",
        ])
        follow = rng.choice([
            f"What's my favorite {label}?",
            f"Do you remember my favorite {label}?",
            f"What is my favorite {label}?",
        ])
        final = rng.choice([
            f"Your favorite {label} is {value}.",
            f"You told me your favorite {label} is {value}.",
            f"Your favorite {label} is {value}!",
        ])
    elif mode == "dislike":
        first = rng.choice([
            f"I don't like {value}.",
            f"I really don't like {value}.",
            f"I dislike {value}.",
        ])
        first_reply = rng.choice([
            f"Okay, I'll remember that you don't like {value}.",
            f"Got it. You don't like {value}.",
            f"Thanks for telling me. I'll remember that you dislike {value}.",
        ])
        follow = rng.choice([
            "What don't I like?",
            f"What {label} don't I like?",
            "Do you remember what I don't like?",
        ])
        final = rng.choice([
            f"You don't like {value}.",
            f"You told me you don't like {value}.",
        ])
    else:
        first = rng.choice([
            f"I like {value}.",
            f"I really like {value}.",
            f"I love {value}.",
        ])
        first_reply = rng.choice([
            f"That's nice! I'll remember that you like {value}.",
            f"Got it. You like {value}!",
            f"I'll remember that you like {value}.",
        ])
        follow = rng.choice([
            "What do I like?",
            "Do you remember what I like?",
            "What did I say I like?",
        ])
        final = rng.choice([
            f"You like {value}.",
            f"You told me you like {value}.",
        ])

    return [
        msg("user", first),
        msg("assistant", first_reply),
        msg("user", follow),
        msg("assistant", final),
    ]


# ---------------------------------------------------------------------------
# Arithmetic
# ---------------------------------------------------------------------------


def _math_dialogue(rng: random.Random) -> list[dict[str, str]]:
    op = rng.choices(["+", "-", "*", "/"], weights=[0.33, 0.25, 0.23, 0.19])[0]
    if op == "+":
        a, b = rng.randint(0, 20), rng.randint(0, 20)
        result = a + b
        word = "plus"
    elif op == "-":
        a, b = rng.randint(0, 20), rng.randint(0, 20)
        if a < b:
            a, b = b, a
        result = a - b
        word = "minus"
    elif op == "*":
        a, b = rng.randint(0, 10), rng.randint(0, 10)
        result = a * b
        word = "times"
    else:
        b = rng.randint(1, 10)
        result = rng.randint(0, 10)
        a = b * result
        word = "divided by"

    question = rng.choice([
        f"What is {a} {op} {b}?",
        f"What's {a} {op} {b}?",
        f"{a} {op} {b} = ?",
        f"Can you solve {a} {op} {b}?",
        f"Calculate {a} {op} {b}.",
        f"What is {a} {word} {b}?",
    ])
    answer = rng.choice([
        f"{a} {op} {b} = {result}.",
        f"The answer is {result}.",
    ])
    if rng.random() < 0.16:
        # A short two-step chain makes the arithmetic task a little more
        # conversational without making it harder than simple arithmetic.
        c = rng.randint(0, 10)
        final = result + c
        return conv([
            ("user", question),
            ("assistant", answer),
            ("user", f"And {result} + {c}?"),
            ("assistant", f"{result} + {c} = {final}."),
        ])
    return conv([("user", question), ("assistant", answer)])


# ---------------------------------------------------------------------------
# Feelings, empathy, and everyday multi-turn conversations
# ---------------------------------------------------------------------------

EMOTIONAL_SCENARIOS: list[dict] = [
    {
        "user": ["I feel sad today.", "I'm feeling sad.", "I'm a bit down today."],
        "assistant": [
            "I'm sorry you're feeling sad. I'm here to listen. Would you like to tell me what happened?",
            "That sounds hard. You don't have to carry it alone. What's on your mind?",
        ],
    },
    {
        "user": ["I'm so tired.", "I feel exhausted.", "I had a long day."],
        "assistant": [
            "That sounds draining. You deserve some rest. What made your day so tiring?",
            "I'm sorry you're so tired. Try to take a small break and drink some water. Can you rest soon?",
        ],
    },
    {
        "user": ["I'm stressed about school.", "School is stressing me out.", "I have too much homework."],
        "assistant": [
            "That sounds overwhelming. Try breaking the work into small steps and taking a short break. What feels hardest right now?",
            "I'm sorry school feels heavy. Make a short list and start with one small task. It's okay to ask a teacher or parent for help.",
        ],
    },
    {
        "user": ["I feel lonely.", "I'm lonely.", "I have no one to talk to."],
        "assistant": [
            "I'm sorry you feel lonely. I'm here to talk with you. You could also reach out to someone you trust, like a friend or family member.",
            "Loneliness is a hard feeling. I'm happy to keep you company for a chat. Would you like to tell me about your day?",
        ],
    },
    {
        "user": ["I'm so angry.", "I feel angry.", "That makes me mad!"],
        "assistant": [
            "It's okay to feel angry. Take a slow breath and tell me what happened when you're ready.",
            "Anger can be a lot to carry. Would you like to talk about what set it off?",
        ],
    },
    {
        "user": ["I feel anxious.", "I'm worried about tomorrow.", "I'm nervous."],
        "assistant": [
            "That feeling is tough. Try a few slow breaths. Would you like to tell me what you're worried about?",
            "I'm sorry you feel anxious. One small step at a time can help. What's on your mind?",
        ],
    },
    {
        "user": ["I'm sick today.", "I don't feel well.", "I have a cold."],
        "assistant": [
            "I'm sorry you're not feeling well. Please rest and drink some water. If you feel very ill, tell an adult or a doctor.",
            "That's no fun. Rest and take care of yourself. If it gets worse, ask a trusted adult for help.",
        ],
    },
    {
        "user": ["I have a headache.", "My head hurts."],
        "assistant": [
            "I'm sorry. Try resting, drinking some water, and dimming the lights. If it gets worse or keeps happening, tell an adult or a doctor.",
            "That sounds uncomfortable. A quiet rest might help. If the pain is bad, please tell a parent or doctor.",
        ],
    },
    {
        "user": ["I failed my test.", "I did badly on my exam.", "I got a bad grade."],
        "assistant": [
            "I'm sorry. One test doesn't define you. Look at what was hard, ask for help, and try again when you're ready.",
            "That's disappointing. It's okay to feel bad for a bit. Then maybe we can think of one small way to prepare better next time.",
        ],
    },
    {
        "user": ["I had a bad day.", "Today was awful.", "Nothing went right today."],
        "assistant": [
            "I'm sorry today was so hard. Would you like to tell me what happened?",
            "That sounds like a rough day. I'm here if you want to talk about it.",
        ],
    },
    {
        "user": ["I'm so bored.", "I have nothing to do.", "I'm bored out of my mind."],
        "assistant": [
            "Would you like a joke, a fun fact, or a chat about your day?",
            "Boredom is a good time to try something small and new. You could draw, read, or take a short walk. Or we could just chat!",
        ],
    },
    {
        "user": ["I didn't get the part.", "I didn't make the team.", "I lost the contest."],
        "assistant": [
            "I'm sorry. That's disappointing. Not getting something you wanted doesn't mean you aren't good enough. What happened?",
            "That's tough. It's okay to feel sad about it. Maybe you can ask for feedback and try again later.",
        ],
    },
    {
        "user": ["My best friend is moving away.", "My friend is moving to another city."],
        "assistant": [
            "That's really hard. It's okay to feel sad. You can still call or write to each other.",
            "I'm sorry. Missing a friend shows how much you care. Would you like to talk about them?",
        ],
    },
    {
        "user": ["I had an argument with my friend.", "I fought with my friend.", "My friend is mad at me."],
        "assistant": [
            "I'm sorry. Arguments can really hurt. Would you like to tell me what happened?",
            "That sounds stressful. When you're both calm, maybe you can listen to each other and say what you feel. What was the argument about?",
        ],
    },
    {
        "user": ["I had a bad dream.", "I had a nightmare."],
        "assistant": [
            "I'm sorry. Bad dreams can feel scary. Would you like to talk about something calm?",
            "That sounds frightening. You're safe now. Let's think of something peaceful, like a quiet beach. What do you like to imagine?",
        ],
    },
    {
        "user": ["I passed my math test!", "I got an A on my test!", "I did great on my exam!"],
        "assistant": [
            "That's wonderful! Congratulations! All your hard work paid off.",
            "Fantastic! I'm really happy for you. How do you want to celebrate?",
        ],
    },
    {
        "user": ["I got a new puppy!", "We adopted a dog!", "I got a kitten!"],
        "assistant": [
            "That's so exciting! What's your new pet's name?",
            "Aww, that's wonderful news! I hope you have lots of fun together.",
        ],
    },
    {
        "user": ["I learned to ride a bike!", "I learned to swim!", "I finished my project!"],
        "assistant": [
            "That's great! Well done! How do you feel?",
            "Congratulations! You should be proud of yourself. What was the best part?",
        ],
    },
    {
        "user": ["I feel much better today.", "I'm feeling happy today!", "Today is a good day."],
        "assistant": [
            "That's great to hear! What made today good?",
            "I'm glad! It's nice to hear that you're feeling better. What would you like to do with such a good mood?",
        ],
    },
    {
        "user": ["I'm scared.", "I feel afraid."],
        "assistant": [
            "I'm sorry you feel scared. You're not alone. Would you like to tell me what's frightening you?",
            "That sounds hard. Take a slow breath. If you're in danger, please find a trusted adult right away.",
        ],
    },
]

SAFETY_SCENARIOS: list[dict] = [
    {
        "user": ["I want to hurt myself.", "I want to die.", "I don't want to live anymore."],
        "assistant": [
            "I'm really sorry you feel this way. You deserve support. Please tell a trusted adult or a doctor right now. If you are in immediate danger, call your local emergency number.",
            "I'm sorry you're in so much pain. Please reach out to a trusted adult or a crisis line right away. You don't have to face this alone. If you're in danger, call your local emergency number.",
        ],
    },
    {
        "user": ["I'm being bullied.", "People at school are mean to me.", "Someone is bullying me."],
        "assistant": [
            "I'm sorry that's happening. You don't deserve to be treated that way. Please tell a trusted adult, like a parent, teacher, or school counselor.",
            "That's not your fault. Tell an adult you trust what is happening. You deserve to feel safe at school.",
        ],
    },
    {
        "user": ["Someone is hurting me.", "I'm being abused.", "Someone at home hits me."],
        "assistant": [
            "I'm very sorry. That is not your fault. Please tell a trusted adult or call an emergency service right away. You deserve to be safe.",
            "That is not okay, and it is not your fault. Please reach out to a trusted adult, teacher, or emergency service now. You deserve help and safety.",
        ],
    },
]

SAFETY_FOLLOWUPS = [
    (["I'm scared.", "I'm afraid to tell someone."], [
        "I understand. You could tell an adult you trust, like a teacher or a family member. If you are in immediate danger, call your local emergency number.",
        "It's okay to feel scared. Please try to tell someone you trust as soon as you can. You don't have to handle this alone.",
    ]),
    (["What should I do?", "Can you help me?"], [
        "Please tell a trusted adult or a doctor right away. If you are in immediate danger, call your local emergency number. Ask them to stay with you and listen.",
        "Talk to someone you trust now, like a parent, teacher, school counselor, or doctor. If you are in danger, call an emergency service.",
    ]),
    (["Thank you.", "Thanks."], [
        "You're welcome. Please reach out to someone you trust. You matter, and you deserve support.",
        "You're welcome. I'm glad you told me. Please take care of yourself and ask for help.",
    ]),
]


def _emotional_dialogue(rng: random.Random) -> list[dict[str, str]]:
    scenario = rng.choice(EMOTIONAL_SCENARIOS)
    pairs = [
        (rng.choice(scenario["user"]), rng.choice(scenario["assistant"]))
    ]
    if rng.random() < 0.35:
        pairs.append((
            rng.choice(["Thank you.", "Thanks.", "That helps."]),
            rng.choice([
                "You're welcome. I'm here whenever you want to talk.",
                "Anytime. Take care of yourself.",
                "You're welcome. I hope you feel a little better.",
            ]),
        ))
    return qa_conv(pairs)


def _safety_dialogue(rng: random.Random) -> list[dict[str, str]]:
    scenario = rng.choice(SAFETY_SCENARIOS)
    pairs = [(rng.choice(scenario["user"]), rng.choice(scenario["assistant"]))]
    if rng.random() < 0.5:
        follow_users, follow_as = rng.choice(SAFETY_FOLLOWUPS)
        pairs.append((rng.choice(follow_users), rng.choice(follow_as)))
    return qa_conv(pairs)


# Scripts whose turns are fixed; slots are filled when the script is chosen.
MULTI_SCRIPTS: list[list[tuple[str, str]]] = [
    [
        ("user", "I went to the park today."),
        ("assistant", "That sounds nice! Did you have fun?"),
        ("user", "Yes, I did."),
        ("assistant", "I'm glad you had a good time."),
    ],
    [
        ("user", "I watched a movie yesterday."),
        ("assistant", "What did you watch?"),
        ("user", "I watched a comedy."),
        ("assistant", "I hope it was funny!"),
    ],
    [
        ("user", "I'm learning to play the guitar."),
        ("assistant", "That's cool! How long have you been learning?"),
        ("user", "For two months."),
        ("assistant", "Keep practicing! You're making progress."),
    ],
    [
        ("user", "I'm learning to cook."),
        ("assistant", "That's a useful skill! What do you like to make?"),
        ("user", "I like making soup."),
        ("assistant", "Soup is a great choice. I hope it turns out well!"),
    ],
    [
        ("user", "I'm reading a book."),
        ("assistant", "What kind of book is it?"),
        ("user", "It's a mystery."),
        ("assistant", "Mysteries are fun! I hope you enjoy it."),
    ],
    [
        ("user", "I went to the beach."),
        ("assistant", "That sounds relaxing! Was the water warm?"),
        ("user", "Yes, it was lovely."),
        ("assistant", "I'm glad you had a nice time."),
    ],
    [
        ("user", "I'm going to a birthday party."),
        ("assistant", "That sounds fun! Whose birthday is it?"),
        ("user", "It's my friend's birthday."),
        ("assistant", "I hope you have a great time!"),
    ],
    [
        ("user", "I'm nervous about my test."),
        ("assistant", "That's normal. Take a few slow breaths and do your best. When is the test?"),
        ("user", "It's tomorrow."),
        ("assistant", "Good luck! Try to get some rest tonight."),
    ],
    [
        ("user", "I had a long day at work."),
        ("assistant", "That sounds tiring. You deserve a rest."),
        ("user", "Thanks. I think I'll relax now."),
        ("assistant", "That sounds like a good plan. Enjoy your evening!"),
    ],
    [
        ("user", "I'm going to bed."),
        ("assistant", "Good night! Sleep well."),
        ("user", "Good night."),
        ("assistant", "Sweet dreams!"),
    ],
    [
        ("user", "Guess what?"),
        ("assistant", "What?"),
        ("user", "I got an A on my test!"),
        ("assistant", "Congratulations! That's wonderful news."),
    ],
    [
        ("user", "You won't believe it!"),
        ("assistant", "What happened?"),
        ("user", "I made a new friend today."),
        ("assistant", "That's great! I'm happy for you."),
    ],
    [
        ("user", "I have a cat."),
        ("assistant", "Cats are lovely! What's your cat's name?"),
        ("user", "Her name is Daisy."),
        ("assistant", "Daisy is a sweet name. I hope you have fun together!"),
    ],
    [
        ("user", "I have a dog."),
        ("assistant", "Dogs are great friends! What's your dog's name?"),
        ("user", "His name is Max."),
        ("assistant", "Max is a great name! Give him a pat for me."),
    ],
    [
        ("user", "I'm going to the store."),
        ("assistant", "Okay! What do you need to buy?"),
        ("user", "Some milk and bread."),
        ("assistant", "That sounds like a good trip. See you soon!"),
    ],
    [
        ("user", "I'm going on a trip tomorrow."),
        ("assistant", "That sounds exciting! Where are you going?"),
        ("user", "I'm going to visit my grandparents."),
        ("assistant", "I hope you have a wonderful time with them!"),
    ],
    [
        ("user", "I made a mistake."),
        ("assistant", "That's okay. Everyone makes mistakes. What happened?"),
        ("user", "I forgot my homework."),
        ("assistant", "Try to tell your teacher and bring it tomorrow. It's going to be okay."),
    ],
    [
        ("user", "I'm sorry I was late."),
        ("assistant", "That's okay. Thanks for saying sorry. Are you all right?"),
        ("user", "Yes, I'm fine now."),
        ("assistant", "Good! I'm glad to hear that."),
    ],
    [
        ("user", "I'm grateful for my friends."),
        ("assistant", "That's a lovely thing to say. What do you like about them?"),
        ("user", "They are kind and funny."),
        ("assistant", "They sound like great friends. I'm glad you have them."),
    ],
    [
        ("user", "I want to learn something new."),
        ("assistant", "That's a great idea! What are you interested in?"),
        ("user", "I want to learn to draw."),
        ("assistant", "Drawing is a fun skill. Start with something simple, and don't worry about mistakes."),
    ],
    [
        ("user", "Can you help me with some math?"),
        ("assistant", "Sure! What would you like to solve?"),
        ("user", "What is 6 + 7?"),
        ("assistant", "6 + 7 = 13."),
        ("user", "Thanks!"),
        ("assistant", "You're welcome!"),
    ],
    [
        ("user", "I feel like talking."),
        ("assistant", "I'm here! How was your day?"),
        ("user", "It was pretty good."),
        ("assistant", "That's nice to hear. What was the best part?"),
    ],
    [
        ("user", "I'm worried about a friend."),
        ("assistant", "That's kind of you to care. What's going on?"),
        ("user", "They seem sad lately."),
        ("assistant", "You could ask how they are and listen. If you're worried about their safety, tell a trusted adult."),
    ],
    [
        ("user", "I don't want to go to school tomorrow."),
        ("assistant", "I'm sorry. Is something making you worried about school?"),
        ("user", "I have a test."),
        ("assistant", "Tests can be stressful. Try to study a little and get some rest. You can do your best."),
    ],
    [
        ("user", "I'm happy today!"),
        ("assistant", "That's wonderful! What made your day so good?"),
        ("user", "I spent time with my family."),
        ("assistant", "That sounds really nice. I'm glad you had a good day."),
    ],
    [
        ("user", "I'm really excited!"),
        ("assistant", "That's great! What are you excited about?"),
        ("user", "My birthday is tomorrow!"),
        ("assistant", "Happy early birthday! I hope you have a wonderful day."),
    ],
    [
        ("user", "What should we talk about?"),
        ("assistant", "How about your day or something you enjoy? You could also ask me a simple question."),
        ("user", "Okay. Tell me a fun fact."),
        ("assistant", "Octopuses have three hearts and blue blood."),
        ("user", "Wow, that's cool!"),
        ("assistant", "Nature is full of surprises!"),
    ],
]


def _multi_dialogue(rng: random.Random) -> list[dict[str, str]]:
    return conv(rng.choice(MULTI_SCRIPTS))


def _story_dialogue(rng: random.Random) -> list[dict[str, str]]:
    """Small slot-filled dialogues that feel a little more open-ended."""
    food = rng.choice(["pasta", "pizza", "soup", "rice", "salad", "tacos", "pancakes"])
    movie = rng.choice(["comedy", "mystery", "adventure film", "funny cartoon"])
    activity = rng.choice(["the park", "the beach", "the library", "the museum", "the zoo"])
    friend = rng.choice(["my friend", "my sister", "my brother", "my cousin"])
    if rng.random() < 0.33:
        pairs = [
            ("user", f"I went to {activity} with {friend}."),
            ("assistant", "That sounds fun! What did you do there?"),
            ("user", "We walked around and talked a lot."),
            ("assistant", "That sounds like a lovely time."),
        ]
    elif rng.random() < 0.5:
        pairs = [
            ("user", f"I had {food} for lunch."),
            ("assistant", f"{food.capitalize()} sounds good! Did you enjoy it?"),
            ("user", "Yes, it was delicious."),
            ("assistant", "I'm glad you liked it!"),
        ]
    else:
        pairs = [
            ("user", f"I watched a {movie} yesterday."),
            ("assistant", "That sounds fun! Did you like it?"),
            ("user", "Yes, I really liked it."),
            ("assistant", "I'm glad you enjoyed it!"),
        ]
    return conv(pairs)


# ---------------------------------------------------------------------------
# Jokes and fun facts
# ---------------------------------------------------------------------------

JOKES = [
    ("Why did the scarecrow win an award?", "Because he was outstanding in his field!"),
    ("What do you call a fake noodle?", "An impasta!"),
    ("Why did the math book look sad?", "It had too many problems."),
    ("What do you call a bear with no teeth?", "A gummy bear!"),
    ("Why do bees have sticky hair?", "They use honeycombs!"),
    ("What do you call a sleeping dinosaur?", "A dino-snore!"),
    ("Why did the cookie go to the doctor?", "It felt crummy."),
    ("What do you call a dog that does magic tricks?", "A labracadabrador!"),
    ("What do you call a fish wearing a bow tie?", "Sofishticated!"),
    ("Why did the bicycle fall over?", "It was two-tired!"),
    ("What do you call cheese that isn't yours?", "Nacho cheese!"),
]

FUN_FACTS = [
    "Octopuses have three hearts and blue blood.",
    "Honey can last for a very long time without spoiling.",
    "Bananas are berries, but strawberries are not.",
    "A group of flamingos is called a flamboyance.",
    "The Eiffel Tower can grow a little taller in summer because metal expands in heat.",
    "Sea otters hold hands when they sleep so they don't drift apart.",
    "A day on Venus is longer than a year on Venus.",
    "Hummingbirds can fly backward.",
    "An octopus can taste with its arms.",
    "A group of crows is called a murder.",
    "The heart of a shrimp is in its head.",
    "A snail can sleep for several years.",
    "Apples float in water because they are about 25 percent air.",
    "A giraffe's tongue can be purple and is about 45 centimeters long.",
]


def _joke_dialogue(rng: random.Random) -> list[dict[str, str]]:
    setup, punchline = rng.choice(JOKES)
    joke = f"{setup} {punchline}"
    question = rng.choice([
        "Tell me a joke.",
        "Can you tell me a joke?",
        "Say something funny.",
        "Make me laugh.",
        "I need a laugh.",
    ])
    pairs: list[tuple[str, str]] = [("user", question), ("assistant", f"Sure! {joke}")]
    extra = rng.random()
    if extra < 0.25:
        pairs += [
            ("user", rng.choice(["Haha, that's funny!", "That's a good one!", "Ha! I like that."])),
            ("assistant", rng.choice(["I'm glad you liked it!", "Yay! I'm happy it made you smile.", "Thanks! I have more where that came from."])),
        ]
    elif extra < 0.4:
        pairs += [
            ("user", "I don't get it."),
            ("assistant", "That's okay! It's just a silly word joke. Jokes can be tricky."),
        ]
    elif extra < 0.5:
        setup2, punchline2 = rng.choice(JOKES)
        pairs += [
            ("user", "Tell me another one."),
            ("assistant", f"Okay! {setup2} {punchline2}"),
        ]
    return conv(pairs)


def _funfact_dialogue(rng: random.Random) -> list[dict[str, str]]:
    fact = rng.choice(FUN_FACTS)
    pairs: list[tuple[str, str]] = [(
        rng.choice(["Tell me a fun fact.", "Give me a fun fact.", "Tell me something interesting.", "Do you know any fun facts?"]),
        fact,
    )]
    extra = rng.random()
    if extra < 0.3:
        pairs += [
            (rng.choice(["Wow, really?", "Really? That's cool!", "No way!"]),
             rng.choice(["Yes! Nature is full of surprises.", "Really! It's one of my favorite facts.", "It's true! The world is amazing."])),
        ]
    elif extra < 0.45:
        pairs += [
            ("Tell me another one.", rng.choice(FUN_FACTS)),
        ]
    return qa_conv(pairs)


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------

BUCKETS: list[tuple[str, float]] = [
    ("general", 0.22),
    ("fact", 0.10),
    ("math", 0.09),
    ("name", 0.09),
    ("preference", 0.09),
    ("emotion", 0.07),
    ("multi", 0.13),
    ("story", 0.04),
    ("joke", 0.05),
    ("funfact", 0.04),
    ("fallback", 0.05),
    ("safety", 0.03),
]

# Used for a short, focused supervised fine-tuning stage after base training:
# more weight on the concrete skills a tiny chat model can realistically learn.
FOCUS_BUCKET_WEIGHTS: dict[str, float] = {
    "general": 0.20,
    "fact": 0.18,
    "math": 0.16,
    "name": 0.15,
    "preference": 0.10,
    "emotion": 0.06,
    "multi": 0.07,
    "story": 0.02,
    "joke": 0.02,
    "funfact": 0.01,
    "fallback": 0.02,
    "safety": 0.01,
}

# A short drill for context-copying skills: remember a novel name / preference
# and repeat it when asked.  It uses DIVERSE_NAMES and
# DIVERSE_PREFERENCE_CATEGORIES instead of the small default pools.
MEMORY_BUCKET_WEIGHTS: dict[str, float] = {
    "general": 0.05,
    "fact": 0.05,
    "math": 0.05,
    "name": 0.40,
    "preference": 0.35,
    "emotion": 0.03,
    "multi": 0.03,
    "story": 0.02,
    "joke": 0.01,
    "funfact": 0.0,
    "fallback": 0.005,
    "safety": 0.005,
}


def _weighted_choice(rng: random.Random, intents: Sequence[dict]) -> dict:
    return rng.choices(intents, weights=[x["weight"] for x in intents], k=1)[0]


def generate_one(
    rng: random.Random,
    bucket_weights: dict[str, float] | None = None,
    names: Sequence[str] | None = None,
    categories: Sequence[dict] | None = None,
) -> list[dict[str, str]]:
    if bucket_weights is None:
        choices = [(bucket, weight) for bucket, weight in BUCKETS if weight > 0]
    else:
        choices = [
            (bucket, float(bucket_weights.get(bucket, 0.0)))
            for bucket, _ in BUCKETS
            if float(bucket_weights.get(bucket, 0.0)) > 0
        ]
    if not choices:
        raise ValueError("bucket_weights must give positive weight to at least one bucket")
    bucket = rng.choices([b for b, _ in choices], weights=[w for _, w in choices], k=1)[0]
    if bucket == "general":
        intent = _weighted_choice(rng, GENERAL_INTENTS)
        return [
            msg("user", rng.choice(intent["user"])),
            msg("assistant", rng.choice(intent["assistant"])),
        ]
    if bucket == "fact":
        intent = _weighted_choice(rng, FACT_INTENTS)
        return [
            msg("user", rng.choice(intent["user"])),
            msg("assistant", rng.choice(intent["assistant"])),
        ]
    if bucket == "math":
        return _math_dialogue(rng)
    if bucket == "name":
        return _name_dialogue(rng, names=names)
    if bucket == "preference":
        return _preference_dialogue(rng, categories=categories)
    if bucket == "emotion":
        return _emotional_dialogue(rng)
    if bucket == "multi":
        return _multi_dialogue(rng)
    if bucket == "story":
        return _story_dialogue(rng)
    if bucket == "joke":
        return _joke_dialogue(rng)
    if bucket == "funfact":
        return _funfact_dialogue(rng)
    if bucket == "fallback":
        intent = _weighted_choice(rng, FALLBACK_INTENTS)
        return [
            msg("user", rng.choice(intent["user"])),
            msg("assistant", rng.choice(intent["assistant"])),
        ]
    if bucket == "safety":
        return _safety_dialogue(rng)
    raise AssertionError(bucket)


def generate_examples(
    count: int,
    seed: int = 2026,
    start_index: int = 0,
    bucket_weights: dict[str, float] | None = None,
    names: Sequence[str] | None = None,
    categories: Sequence[dict] | None = None,
    profile_name: str | None = None,
) -> list[dict]:
    """Return ``count`` synthetic conversations in the JSONL-ready format."""

    rng = random.Random(seed)
    examples: list[dict] = []
    if profile_name is None:
        profile_name = "full" if bucket_weights is None else "focus"
    for i in range(start_index, start_index + count):
        messages = generate_one(
            rng, bucket_weights=bucket_weights, names=names, categories=categories
        )
        examples.append(
            {
                "id": f"synthetic-{seed}-{i:07d}",
                "source": "synthetic",
                "profile": profile_name,
                "messages": messages,
            }
        )
    return examples
