// The Mac app's program: starts Studio with the app's own Python, and the newer code of a code-only update when there
// is one. Its output goes to ~/.aertak/studio.log.
// A second process waits until Studio ends, and starts the error window's program, which shows it after a crash.
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/event.h>
#include <sys/stat.h>
#include <unistd.h>

static void wait_for_end(pid_t studio) {
    int queue = kqueue();
    struct kevent end;
    EV_SET(&end, studio, EVFILT_PROC, EV_ADD | EV_ONESHOT, NOTE_EXIT, 0, NULL);
    if (queue >= 0 && kevent(queue, &end, 1, NULL, 0, NULL) == 0)  // Fails when Studio has already ended.
        while (kevent(queue, NULL, 0, &end, 1, NULL) < 0 && errno == EINTR) {}
    if (queue >= 0) close(queue);
}

// The first word of a file, such as runtime/id.txt; 0 when there is none.
static int word(const char *dir, const char *name, char *out, int size) {
    char path[PATH_MAX], format[16];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    snprintf(format, sizeof format, "%%%ds", size - 1);
    FILE *f = fopen(path, "r");
    int ok = f && fscanf(f, format, out) == 1;
    if (f) fclose(f);
    return ok;
}

// The version of the code in a folder, as one number to compare; -1 when it has none.
static long version_of(const char *dir) {
    char path[PATH_MAX], line[256];
    int a, b, c;
    long v = -1;
    snprintf(path, sizeof path, "%s/src/aertak/__init__.py", dir);
    FILE *f = fopen(path, "r");
    while (f && v < 0 && fgets(line, sizeof line, f))
        if (sscanf(line, "__version__ = \"%d.%d.%d", &a, &b, &c) == 3) v = (a * 1000L + b) * 1000L + c;
    if (f) fclose(f);
    return v;
}

int main(int argc, char **argv) {
    char raw[PATH_MAX], exe[PATH_MAX], python[PATH_MAX], path[PATH_MAX], app[PATH_MAX], update[PATH_MAX];
    char want[64], have[64], name[64];
    uint32_t size = sizeof raw;
    if (_NSGetExecutablePath(raw, &size) != 0 || !realpath(raw, exe)) return 1;
    for (int i = 0; i < 2; i++) *strrchr(exe, '/') = 0;  // .../Contents
    if (snprintf(python, sizeof python, "%s/Resources/app/runtime/python/bin/python3", exe) >= (int)sizeof python) return 1;
    const char *home = getenv("AERTAK_HOME");
    if (home) snprintf(path, sizeof path, "%s", home);
    else snprintf(path, sizeof path, "%s/.aertak", getenv("HOME") ? getenv("HOME") : "/tmp");
    mkdir(path, 0755);
    if (chdir(path) == 0) {
        int log = open("studio.log", O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (log >= 0) { dup2(log, 1); dup2(log, 2); }
    }
    unsetenv("PYTHONHOME");
    unsetenv("PYTHONPATH");
    setenv("PYTHONUTF8", "1", 1);
    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("PYTHONDONTWRITEBYTECODE", "1", 1);  // The signed app must not change.
    // A code-only update (aertak/update.py) is outside the signed app, in the folder of <home> that app.txt names.
    // Its code comes first when it was made for this app's runtime and is newer than the app's own.
    snprintf(app, sizeof app, "%s/Resources/app", exe);
    if (word(path, "app.txt", name, sizeof name) && snprintf(update, sizeof update, "%s/%s", path, name) > 0
        && word(app, "runtime/id.txt", want, sizeof want) && word(update, "runtime/id.txt", have, sizeof have)
        && strcmp(want, have) == 0 && version_of(update) > version_of(app)) {
        strncat(update, "/src", sizeof update - strlen(update) - 1);
        setenv("PYTHONPATH", update, 1);
    }
    pid_t studio = getpid();  // Kept by execv.
    if (fork() == 0) {
        char pid[16];
        snprintf(pid, sizeof pid, "%d", (int)studio);
        wait_for_end(studio);
        execl(python, python, "-m", "aertak.crash", "--after", pid, "studio.log", (char *)NULL);
        _exit(1);
    }
    char **args = calloc(argc + 5, sizeof *args);
    int n = 0;
    args[n++] = python; args[n++] = "-u"; args[n++] = "-m"; args[n++] = "aertak.studio";
    for (int i = 1; i < argc; i++)
        if (strncmp(argv[i], "-psn", 4) != 0) args[n++] = argv[i];
    execv(python, args);
    perror(python);
    return 1;
}
