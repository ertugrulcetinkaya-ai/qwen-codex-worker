import 'package:flutter_test/flutter_test.dart';
import 'package:testing_app/models/favorites.dart';

void main() {
  test('duplicate additions and absent removals do not notify', () {
    final favorites = Favorites();
    var notifications = 0;
    favorites.addListener(() => notifications++);
    favorites.add(7);
    favorites.add(7);
    expect(favorites.items, [7]);
    expect(notifications, 1);
    favorites.remove(8);
    expect(favorites.items, [7]);
    expect(notifications, 1);
    favorites.remove(7);
    expect(favorites.items, isEmpty);
    expect(notifications, 2);
  });
}
