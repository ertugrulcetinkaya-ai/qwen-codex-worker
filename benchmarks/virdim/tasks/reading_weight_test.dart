import 'package:flutter_test/flutter_test.dart';
import 'package:virdim/core/data/risale_catalog.dart';
import 'package:virdim/core/services/risale_reading_weight.dart';

void main() {
  const paragraph = RisaleParagraph(
    id: 'sample',
    order: 1,
    content: [
      RisaleContentRun.text(script: 'turkish', text: 'A\u200bB'),
      RisaleContentRun.text(script: 'arabic', text: '\u200fبَ\u200f'),
    ],
  );
  final catalog = RisaleCatalog(
    workId: risaleSozlerWorkId,
    title: 'Sentetik',
    sourceFamily: 'fixture',
    privateUseOnly: false,
    payloadSha256: '',
    sections: [
      RisaleSection(
        id: 'section',
        title: 'Sentetik',
        order: 1,
        paragraphs: [paragraph],
      ),
    ],
  );

  test('standalone invisible controls contribute zero to reading weight', () {
    expect(risaleReadingWeightForText('AB بَ'), 3.5);
    final index = RisaleReadingWeightIndex.forCatalog(catalog);
    expect(index.totalWeight, 3.5);
    expect(index.reachedWeightInSectionThrough('section', 'sample'), 3.5);
    expect(paragraph.plainText, 'A\u200bB\u200fبَ\u200f');
  });
}
