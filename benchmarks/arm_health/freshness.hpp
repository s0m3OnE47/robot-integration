#pragma once
#include <array>
#include <cstdint>

// One instance per run. Call tick even with no frames. No hardware writes.
class Freshness {
 public:
  using Time = std::int64_t;
  static constexpr Time period = 20'000'000;  // ns, 50 Hz diagnostic stream
  static constexpr Time stale = 3 * period;
  enum class State { Waiting, Fresh, Stale };
  enum class Event { Timeout, Recovered };
  using Report = void (*)(int, Time, Event);
  explicit Freshness(Report report) : report_(report) {}

  bool tick(Time now) {
    if (now < clock_) return false;
    clock_ = now;
    for (int i = 0; i < 16; ++i) {
      auto& s = slots_[i];
      if (now - s.last >= stale && s.state != State::Stale) {
        s.state = State::Stale;
        s.good = 0;
        report_(i, now, Event::Timeout);
      }
    }
    return true;
  }

  bool receive(int id, Time now) {
    if (id < 0 || id >= 16 || now <= 0 || now <= slots_[id].last || !tick(now))
      return false;
    auto& s = slots_[id];
    const Time gap = now - s.last;
    s.last = now;
    if (s.state == State::Stale) {
      // Three samples with TWO nominally spaced intervals.
      s.good = gap >= period / 2 && gap <= 3 * period / 2 ? s.good + 1 : 1;
      if (s.good >= 3) {
        s.state = State::Fresh;
        report_(id, now, Event::Recovered);
      }
    } else {
      s.state = State::Fresh;
    }
    return true;
  }

  bool healthy() const {
    for (const auto& s : slots_)
      if (s.state != State::Fresh) return false;
    return true;
  }

 private:
  struct Slot {
    Time last = 0;
    int good = 0;
    State state = State::Waiting;
  };
  std::array<Slot, 16> slots_{};
  Time clock_ = 0;
  Report report_;
};
