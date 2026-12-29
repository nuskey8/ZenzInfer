#ifndef ZENZINFER_H
#define ZENZINFER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct zenz_engine zenz_engine;

typedef struct {
    const char *before;     /* Left context (U+EE02). May be NULL. */
    const char *after;      /* Right context (U+EE07). May be NULL. */
    const char *profile;    /* Profile text (U+EE03). May be NULL. */
    const char *topic;      /* Topic text (U+EE04). May be NULL. */
    const char *style;      /* Style text (U+EE05). May be NULL. */
    const char *preference; /* Preference text (U+EE06). May be NULL. */
} zenz_context_t;

typedef struct {
    float log_probability;  /* Includes EOS. Higher is better. */
    int32_t matched_tokens; /* Greedy prefix length, excluding EOS. */
    int32_t next_token;     /* First disagreement or prediction after the candidate. */
} zenz_score_t;

/*
 * Use each engine serially. Strings are NUL-terminated UTF-8.
 * Functions returning `const char *` return NULL on success or a static error
 * name on failure. Never free the returned error string.
 */
const char *zenz_open(const char *path, size_t threads, size_t context, zenz_engine **out);
void zenz_close(zenz_engine *engine);
void zenz_reset(zenz_engine *engine);

/* `ctx` may be NULL. `*out` is borrowed until the next conversion or close. */
const char *zenz_convert(
    zenz_engine *engine,
    const char *reading,
    const zenz_context_t *ctx,
    size_t max_tokens,
    const char **out
);

/* Supply `count` output slots matching `candidates`. `ctx` may be NULL. */
const char *zenz_score(
    zenz_engine *engine,
    const char *reading,
    const zenz_context_t *ctx,
    const char *const *candidates,
    size_t count,
    zenz_score_t *out
);

#ifdef __cplusplus
}
#endif

#endif
