import 'package:flutter_test/flutter_test.dart';
import 'package:virdim/core/data/risale_catalog.dart';
import 'package:virdim/core/models/reading_models.dart';
import 'package:virdim/core/services/istanbul_calendar.dart';
import 'package:virdim/core/services/smart_reading_plan.dart';

void main() {
  const calendar = IstanbulCalendar();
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
          RisaleParagraph(id: 'one', order: 1, text: 'Deneme'),
          RisaleParagraph(id: 'two', order: 2, text: 'Örnek'),
        ],
      ),
    ],
  );

  SmartReadingPlanPreview generate(String start) =>
      const SmartReadingPlanGenerator().generate(
        id: 'fixture',
        name: 'Sentetik plan',
        createdAtUtc: DateTime.utc(2026),
        startDateLocal: start,
        durationDays: 2,
        scope: [
          ReadingPlanWorkScope(workId: catalog.workId, sectionIds: ['section']),
        ],
        catalogs: {catalog.workId: catalog},
      );

  test('civil date formatter rejects years outside the date key domain', () {
    expect(calendar.dateKey(DateTime.utc(1)), '0001-01-01');
    expect(() => calendar.dateKey(DateTime.utc(0)), throwsRangeError);
    expect(() => calendar.dateKey(DateTime.utc(10000)), throwsRangeError);
  });

  test('reading preview rejects dates beyond year 9999 as invalid input', () {
    expect(() => generate('9999-12-31'), throwsFormatException);
  });

  test('reading preview permits a plan ending on the last supported day', () {
    final days = generate('9999-12-30').plan.days;
    expect(days.map((day) => day.dateLocal), ['9999-12-30', '9999-12-31']);
    expect(
      days.every((day) => calendar.parseDateKey(day.dateLocal) != null),
      isTrue,
    );
  });
}
