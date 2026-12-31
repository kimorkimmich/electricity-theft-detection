package com.electricitytheft;

import java.io.BufferedReader;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.OpenOption;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.HexFormat;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.TimeUnit;

import com.sun.nio.file.ExtendedOpenOption;

/** Bounded, private bytes. Membership validation and every parser see this same authenticated image. */
public final class VerifiedInput {
    private static final boolean WINDOWS = java.io.File.separatorChar == '\\';
    private final Path source;
    private final byte[] bytes;

    private VerifiedInput(Path source, byte[] bytes) {
        this.source = source;
        this.bytes = bytes;
    }

    // For display and audit logs only. Never reopen this path for data.
    Path source() {
        return source;
    }

    public BufferedReader reader() {
        return new BufferedReader(new InputStreamReader(new ByteArrayInputStream(bytes),
                StandardCharsets.UTF_8.newDecoder()));
    }

    static VerifiedInput capture(Path path, String expected) throws IOException {
        var before = inspect(path);
        long limit = Set.of(DevelopmentDataAccess.MANIFEST, ReleaseV2.MANIFEST).contains(path.getFileName().toString())
                ? 1024 * 1024 : 256L * 1024 * 1024;
        if (before.size() <= 0 || before.size() > limit) throw new IOException("Invalid development input size");
        Set<OpenOption> options = WINDOWS
                ? Set.of(StandardOpenOption.READ, LinkOption.NOFOLLOW_LINKS,
                        ExtendedOpenOption.NOSHARE_WRITE, ExtendedOpenOption.NOSHARE_DELETE)
                : Set.of(StandardOpenOption.READ, LinkOption.NOFOLLOW_LINKS);
        byte[] bytes;
        try (var channel = Files.newByteChannel(path, options)) {
            requireSingleLink(path);
            if (channel.size() != before.size()) throw new IOException("Development input changed before read");
            bytes = new byte[(int) before.size()];
            var buffer = ByteBuffer.wrap(bytes);
            while (buffer.hasRemaining()) {
                if (channel.read(buffer) < 0) throw new IOException("Truncated development input");
            }
            var after = inspect(path);
            if (channel.size() != bytes.length || after.size() != bytes.length
                    || !Objects.equals(before.fileKey(), after.fileKey())
                    || !before.lastModifiedTime().equals(after.lastModifiedTime())
                    || !before.creationTime().equals(after.creationTime())) {
                throw new IOException("Development input changed during read");
            }
        }
        String digest = HexFormat.of().formatHex(DevelopmentDataAccess.sha256().digest(bytes));
        if (!digest.equals(expected)) throw new IOException("Fingerprint mismatch: " + path.getFileName());
        return new VerifiedInput(path, bytes);
    }

    private static BasicFileAttributes inspect(Path path) throws IOException {
        DevelopmentDataAccess.checkDirectory(path.getParent());
        var attrs = Files.readAttributes(path, BasicFileAttributes.class, LinkOption.NOFOLLOW_LINKS);
        if (!attrs.isRegularFile() || !path.toRealPath().equals(path)) {
            throw new IOException("Missing or redirected development input");
        }
        return attrs;
    }

    private static void requireSingleLink(Path path) throws IOException {
        if (!WINDOWS) {
            if (!Integer.valueOf(1).equals(Files.getAttribute(path, "unix:nlink", LinkOption.NOFOLLOW_LINKS))) {
                throw new IOException("Linked development input");
            }
            return;
        }
        // Windows NIO does not expose nlink. Use the OS metadata command directly, with no shell.
        Path tool = Path.of(System.getenv("SystemRoot"), "System32", "fsutil.exe");
        var process = new ProcessBuilder(tool.toString(), "hardlink", "list", path.toString())
                .redirectError(ProcessBuilder.Redirect.DISCARD).start();
        try (var output = process.inputReader()) {
            if (!process.waitFor(10, TimeUnit.SECONDS) || process.exitValue() != 0
                    || output.lines().filter(line -> !line.isBlank()).limit(2).count() != 1) {
                throw new IOException("Expected a single verifiable development file link");
            }
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted during link verification", ex);
        } finally {
            if (process.isAlive()) process.destroyForcibly();
        }
    }
}
