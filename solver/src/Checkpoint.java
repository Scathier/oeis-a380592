import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Simple, human-readable, atomic per-(n, prime) checkpoint storage.
 * Format: key=value lines in checkpoints/n<N>_p<PRIME>.ckpt
 */
public final class Checkpoint {

    public static Path pathFor(Path dir, int n, long prime, String tag) {
        String suffix = (tag == null || tag.isEmpty()) ? "" : ("_" + tag);
        return dir.resolve("n" + n + "_p" + prime + suffix + ".ckpt");
    }

    public static boolean exists(Path file) {
        return Files.isRegularFile(file);
    }

    public static Map<String, String> load(Path file) throws IOException {
        Map<String, String> map = new LinkedHashMap<>();
        List<String> lines = Files.readAllLines(file, StandardCharsets.UTF_8);
        for (String line : lines) {
            String trimmed = line.trim();
            if (trimmed.isEmpty() || trimmed.startsWith("#")) continue;
            int eq = trimmed.indexOf('=');
            if (eq > 0) {
                map.put(trimmed.substring(0, eq).trim(), trimmed.substring(eq + 1).trim());
            }
        }
        return map;
    }

    public static void save(Path file, Map<String, String> entries) throws IOException {
        Files.createDirectories(file.getParent());
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, String> e : entries.entrySet()) {
            sb.append(e.getKey()).append('=').append(e.getValue()).append('\n');
        }
        Path tmp = file.resolveSibling(file.getFileName().toString() + ".tmp");
        Files.writeString(tmp, sb.toString(), StandardCharsets.UTF_8);
        Files.move(tmp, file, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
    }
}
