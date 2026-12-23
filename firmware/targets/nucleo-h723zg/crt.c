/* The device's startup file calls __libc_init_array, which calls _init. Programs are linked
   without the compiler's start files, so the function is supplied here; no constructor
   depends on it. */
void _init(void);

void _init(void)
{
}
