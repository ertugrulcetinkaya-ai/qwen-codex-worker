import 'package:flutter_test/flutter_test.dart';
import 'package:virdim/core/data/risale_catalog.dart';
import 'package:virdim/core/services/offline_search_index.dart';
import 'package:virdim/core/services/search_text_normalizer.dart';

void main() {
  const decomposed = 'I\u0307ğne';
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
        paragraphs: [
          RisaleParagraph(id: 'first', order: 1, text: '$decomposed mavi kutu'),
          RisaleParagraph(id: 'second', order: 2, text: 'Kutu, iğne'),
          RisaleParagraph(id: 'third', order: 3, text: 'Kutu tek başına'),
        ],
      ),
    ],
  );
  final index = OfflineSearchIndex.build(risale: catalog);

  test('Turkish search normalizes canonically equivalent lettering', () {
    expect(SearchTextNormalizer.turkish(decomposed), 'iğne');
    expect(SearchTextNormalizer.turkish('I'), 'ı');
    expect(index.search('iğne').totalMatchCount, 2);
  });

  test('all Turkish query tokens match in any order within one document', () {
    final result = index.search('iğne kutu', workId: risaleSozlerWorkId);
    expect(result.totalMatchCount, 2);
    expect(result.results.map((item) => item.target.logicalUnitId), [
      'first',
      'second',
    ]);
    expect(result.results.first.displayText, '$decomposed mavi kutu');
    expect(index.search('kutu', workId: 'missing').totalMatchCount, 0);
    expect(index.search('iğne ب').language, SearchQueryLanguage.unsupported);
  });
}
