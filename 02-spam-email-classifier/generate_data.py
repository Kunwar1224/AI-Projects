import csv
import random

spam_templates = [
    'Congratulations! You won {}. Claim now!',
    'FREE {}! Limited time offer!',
    'Act now! {} waiting for you!',
    'WINNER! You get a free {}!',
    'Claim your {} now!',
    'URGENT: {} available!',
    'You have been selected for {}!',
    'FREE FREE FREE! Win {}!',
    'Exclusive offer: {} just for you!',
    'Cash prize {}! Call now!',
]
spam_items = ['1000000 dollars', 'iPhone', 'car', 'vacation', 'laptop', 'gift card', 'membership', 'iPad', '50000 dollars', '10000 dollars']

ham_templates = [
    'Can you {}?',
    'Meeting {}.',
    'I need the {}.',
    'Please review the {}.',
    'I will be {}.',
    'The {} has been submitted.',
    'Thanks for {}.',
    'Can we meet {}?',
    'The project is {}.',
    'Please send me the {}.',
]
ham_items = ['pick up groceries', 'rescheduled to 3 PM', 'report by Friday', 'code changes', 'working from home', 'proposal', 'your help', 'tomorrow', 'on track', 'document']

rows = []
for i in range(50):
    for t, item in zip(spam_templates, spam_items):
        rows.append([t.format(item), 'spam'])
    for t, item in zip(ham_templates, ham_items):
        rows.append([t.format(item), 'ham'])

random.shuffle(rows)

with open('spam_dataset.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['message', 'label'])
    writer.writerows(rows[:100])

print(f'Created 100 samples')
