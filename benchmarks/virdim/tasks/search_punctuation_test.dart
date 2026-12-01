import 'package:flutter_test/flutter_test.dart';
import 'package:virdim/core/data/risale_catalog.dart';
import 'package:virdim/core/services/offline_search_index.dart';

void main() {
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
          RisaleParagraph(id: 'sample', order: 1, text: 'Deneme kayıt'),
        ],
      ),
    ],
  );
  final index = OfflineSearchIndex.build(risale: catalog);

  test('plain and genuinely mixed-script queries keep their behavior', () {
    expect(index.search('deneme kayıt').totalMatchCount, 1);
    expect(index.search('deneme ب').language, SearchQueryLanguage.unsupported);
  });

  test('Arabic punctuation alone does not make Turkish queries mixed', () {
    final result = index.search('Deneme، kayıt');
    expect(result.language, SearchQueryLanguage.turkish);
    expect(result.results.single.target.logicalUnitId, 'sample');
    expect(result.results.single.displayText, 'Deneme kayıt');
  });
}
