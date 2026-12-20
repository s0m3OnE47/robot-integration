#include "freshness.hpp"
#include <iostream>
#include <sstream>
#include <string>

void report(int id, Freshness::Time t, Freshness::Event ev) {
  std::cout << "can" << id / 8 << "/J" << id % 8 + 1 << ' ' << t
            << (ev == Freshness::Event::Timeout ? " stale" : " recovered") << std::endl;
}

int main() {
  Freshness monitor(report);
  for (std::string line; std::getline(std::cin, line);) {
    std::istringstream in(line);
    Freshness::Time t;
    int id;
    std::string junk;
    if (!(in >> t >> id) || (in >> junk)) return 2;
    if (!(id == -1 ? monitor.tick(t) : monitor.receive(id, t))) return 2;
  }
  return monitor.healthy() ? 0 : 1;
}
