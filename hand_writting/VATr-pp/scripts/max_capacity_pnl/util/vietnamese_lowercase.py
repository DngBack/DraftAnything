"""Development benchmark for lowercase glyphs absent from the PnL addition."""
from collections import Counter

from data.vietnamese import PackedH5
from util.vietnamese_uppercase import PhraseBenchmark, align_errors


# Two word contexts per target. Loanwords cover f, j, w and z.
CONTEXTS = {
    'a': 'anh quan', 'e': 'em xe', 'f': 'fan golf', 'j': 'jeep jazz',
    'q': 'qua quyết', 'w': 'web kiwi', 'y': 'ngày máy', 'z': 'zero pizza',
    'à': 'làm thành', 'á': 'cách phát', 'â': 'nhân xây', 'ã': 'lãnh xã',
    'è': 'đèn nghèo', 'é': 'bé phép', 'ê': 'trên viên', 'ì': 'mình trình',
    'í': 'chính thích', 'ò': 'còn phòng', 'ó': 'nói nhóm', 'ô': 'không công',
    'õ': 'rõ ngõ', 'ù': 'cùng mùa', 'ú': 'chúng giúp', 'ý': 'ký quý',
    'ă': 'năm văn', 'ĩ': 'nghĩa vĩnh', 'ũ': 'cũng cũ', 'ơ': 'hơn thương',
    'ạ': 'bạn đạo', 'ả': 'phải quả', 'ấ': 'cấp đất', 'ầ': 'đầu phần',
    'ẩ': 'chuẩn phẩm', 'ẫ': 'dẫn mẫu', 'ậ': 'nhận tập', 'ắ': 'bắt thắng',
    'ằ': 'bằng nằm', 'ặ': 'mặt gặp', 'ẹ': 'mẹ đẹp', 'ẻ': 'trẻ thẻ',
    'ẽ': 'sẽ rẽ', 'ế': 'đến tiếp', 'ề': 'điều tiền', 'ể': 'biển kiểm',
    'ễ': 'diễn lễ', 'ệ': 'việc hiện', 'ỉ': 'chỉ nghỉ', 'ị': 'định địa',
    'ọ': 'học chọn', 'ỏ': 'hỏi nhỏ', 'ố': 'đối sống', 'ồ': 'đồng buồn',
    'ổ': 'đổi tuổi', 'ỗ': 'mỗi chỗ', 'ộ': 'một hội', 'ớ': 'nước mới',
    'ờ': 'người đường', 'ở': 'trở sở', 'ợ': 'được hợp', 'ụ': 'vụ phục',
    'ủ': 'chủ đủ', 'ứ': 'chức sức', 'ừ': 'từ rừng', 'ử': 'xử cửa',
    'ữ': 'những giữa', 'ự': 'thực tự', 'ỳ': 'kỳ lỳ', 'ỷ': 'kỷ quỷ',
    'ỹ': 'kỹ mỹ',
}


class LowercaseBenchmark(PhraseBenchmark):
    label = 'lowercase'

    def __init__(self, manifest, num_examples, output, device):
        dataset = PackedH5(manifest, split='train')
        pnl_indices = [i for i in dataset.indices if dataset.is_pnl(i)]
        if not pnl_indices:
            raise ValueError('Manifest has no PnL samples in the train split')
        pnl_counts = Counter(c for i in pnl_indices for c in dataset.labels[i])
        train_counts = Counter(c for i in dataset.indices for c in dataset.labels[i])
        self.pnl_samples = len(pnl_indices)
        self.targets = {c: train_counts[c] for c in self.alphabet_from(manifest, pnl_counts)}
        if not self.targets:
            raise ValueError('Every lowercase glyph in the alphabet occurs in the PnL train subset')
        self.contexts = {}
        for char in self.targets:
            context = CONTEXTS.get(char, '')
            words = context.split()
            if len(set(words)) != 2 or any(char not in word for word in words):
                raise ValueError(f'Expected two distinct word contexts for {char!r}')
            self.contexts[char] = words
        cases = [(char, ' '.join(words)) for char, words in self.contexts.items()]
        super().__init__(manifest, num_examples, output, device, cases, panel_rows_per_page=20)

    @staticmethod
    def alphabet_from(manifest, counts):
        return (c for c in manifest['alphabet'] if c.islower() and counts[c] == 0)

    def score_predictions(self, predictions):
        from train_vietnamese import edit_distance, unaccent

        results = {c: Counter() for c in self.targets}
        confusions = {c: Counter() for c in self.targets}
        edits = Counter()
        chars = bases = 0
        for row in predictions:
            ref, hyp = row['reference'], row['prediction']
            lower = hyp.lower()
            plain_ref, plain_hyp = unaccent(ref), unaccent(lower)
            chars += len(ref)
            bases += len(plain_ref)
            edits['strict'] += edit_distance(ref, hyp)
            edits['lower'] += edit_distance(ref, lower)
            edits['plain'] += edit_distance(plain_ref, plain_hyp)
            edits['exact'] += ref == hyp
            edits['exact_lower'] += ref == lower
            for char, _, predicted in align_errors(ref, hyp):
                if char not in results:
                    continue
                item = results[char]
                item['samples'] += 1
                item['correct'] += char == predicted
                item['correct_lower'] += char == predicted.lower()
                item['base_errors'] += unaccent(char) != unaccent(predicted.lower())
                if char != predicted:
                    confusions[char][predicted or '∅'] += 1
        samples = sum(r['samples'] for r in results.values())
        return {
            'pnl_train_samples': self.pnl_samples,
            'target_selection': 'Lowercase glyphs in the checkpoint alphabet with zero occurrences in PnL train labels (NFC).',
            'contexts': self.contexts,
            'samples': len(predictions),
            'cer': edits['strict'] / chars,
            'cer_case_insensitive': edits['lower'] / chars,
            'cer_without_diacritics': edits['plain'] / bases,
            'exact': edits['exact'] / len(predictions),
            'exact_case_insensitive': edits['exact_lower'] / len(predictions),
            'target_samples': samples,
            'target_accuracy': sum(r['correct'] for r in results.values()) / samples,
            'target_accuracy_case_insensitive': sum(r['correct_lower'] for r in results.values()) / samples,
            'per_char': {
                c: {
                    'pnl_train_occurrences': 0,
                    'merged_train_occurrences': self.targets[c],
                    'samples': r['samples'],
                    'correct': r['correct'],
                    'accuracy': r['correct'] / r['samples'],
                    'accuracy_case_insensitive': r['correct_lower'] / r['samples'],
                    'base_letter_error': r['base_errors'] / r['samples'],
                    'top_confusions': confusions[c].most_common(3),
                }
                for c, r in results.items()
            },
        }

    @staticmethod
    def score_summary(metrics):
        return {key: metrics[key] for key in ('target_samples', 'target_accuracy', 'target_accuracy_case_insensitive')}

    def panel_label(self, target, phrase):
        return f'[{target}] PnL: 0 · train: {self.targets[target]:,}'

    @staticmethod
    def panel_match(phrase, prediction):
        return prediction == phrase
