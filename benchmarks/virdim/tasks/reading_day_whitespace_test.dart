import 'package:flutter_test/flutter_test.dart';
import 'package:virdim/core/data/reading_day_metrics.dart';

void main() {
  test(
    'ordinary whitespace and supplementary characters keep their counts',
    () {
      expect(visibleArabicCharacterCount(' 𞸀\nب '), 2);
      expect(visibleArabicTokenCount(' 𞸀\nب '), 2);
    },
  );

  test('Unicode NEXT LINE counts only as a token separator', () {
    const text = '\u0085ب\u0085\u0085ت\u0085';
    expect(visibleArabicCharacterCount(text), 2, reason: 'visible characters');
    expect(visibleArabicTokenCount(text), 2, reason: 'visible tokens');
    expect(visibleArabicTokenCount('\u0085'), 0);
  });
}
