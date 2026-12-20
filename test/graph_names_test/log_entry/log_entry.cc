// The library's class is only declared here (Abseil's log_entry library:
// absl::LogEntry is defined by log_internal_message), so its wrapper holds a
// forward declaration of LogEntry, the name its target's module would have.
namespace gn {
class LogEntry;
int is_entry(const LogEntry* e) { return e != nullptr ? 1 : 0; }
}  // namespace gn
